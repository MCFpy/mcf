"""
Contains functions for building the forest.

Created on Thu May 11 16:30:11 2023

@author: MLechner
# -*- coding: utf-8 -*-
"""
from copy import deepcopy
from time import time
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame, concat
try:
    import ray
except (ImportError, OSError):
    ray = None
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from mcf import mcf_forest_data as mcf_fo_data
from mcf import mcf_forest_add as mcf_fo_add
from mcf import mcf_forest_asdict as mcf_fo_asdict
from mcf import mcf_forest_splitting as mcf_fo_split
from mcf import mcf_general as mcf_gp
from mcf import mcf_print_stats as mcf_ps
from mcf import mcf_variable_importance as mcf_vi
from mcf import mcfoptp_parallel_backend_ray_classical as mcf_ray
from mcf.mcf_bias_adjustment import compute_ba_arrays, get_ba_data_train
from mcf.mcf_general_sys import print_mememory_statistics, find_no_of_workers
from mcf.mcf_local_centering import centering_data_for_round
from mcf.mcf_init_update_helper import sub_size_eval
from mcf.mcf_versions import tv_scores
from mcf.mcfoptp_parallel_backend_forest_executor import make_forest_executor
from mcf.mcfoptp_parallel_backends_base import (batched_tasks, batch_size_fct, TaskSpec,
                                                ParallelExecutor, print_runtime_info,
                                                )
if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg, CtGrid
    from mcf.mcf_init_train import CfCfg
    from mcf.mcf_init_predict import PBiasAdjustmentCfg as PBaCfg


def train_forest(mcf_: 'ModifiedCausalForest',
                 tree_df: DataFrame,
                 fill_y_df: DataFrame,
                 title: str = '', *,
                 iv_donor_column: str | None = None,
                 chunk_sample_size: int | None = None,
                 ) -> tuple['CfCfg', 'PBaCfg', list[list[dict[str, Any]]],
                            float, dict[str, Any] | None]:
    """Train the forest and do variable importance measures."""
    gen_cfg, cf_cfg, forest_list = mcf_.gen_cfg, mcf_.cf_cfg, mcf_.forest
    p_ba_cfg, gen_tv_cfg, var_cfg = mcf_.p_ba_cfg,  mcf_.gen_tv_cfg, mcf_.var_cfg
    seed, time_vi = 9324561, 0
    if iv_donor_column is not None:
        # Chunk selection uses index labels. Repeated input labels must not duplicate donor rows.
        if not tree_df.index.is_unique:
            tree_df = tree_df.reset_index(drop=True)
        if not fill_y_df.index.is_unique:
            fill_y_df = fill_y_df.reset_index(drop=True)
    if gen_cfg.with_output:
        mcf_ps.print_mcf(gen_cfg, '=' * 100 + f'\nTraining of Modified Causal Forest {title}')
    if gen_cfg.any_eff:
        cf_cfg.est_rounds = ('regular', 'additional',)
    else:
        cf_cfg.est_rounds = ('regular', )

    obs = len(tree_df) + len(fill_y_df) if chunk_sample_size is None else chunk_sample_size

    if p_ba_cfg.yes:
        additional_data = None
        if gen_cfg.any_eff:
            additional_data = (centering_data_for_round(mcf_, fill_y_df, additional=True),
                               centering_data_for_round(mcf_, tree_df, additional=True),
                               )
        prog_r, prop_r, x_r, prog_a, prop_a, x_a, ba_feature_maps = compute_ba_arrays(
            mcf_, train_df=tree_df, predict_df=fill_y_df, additional_data=additional_data,
            )
        del additional_data
    else:
        prog_r = prop_r = x_r = prog_a = prop_a = x_a = None
    main_scores_yes = False
    if gen_tv_cfg.yes and gen_tv_cfg.addscores:
        tv_scores_main_dc_list, tv_scores_version_by_round = [], []
        main_scores_yes = ('prop_main' in gen_tv_cfg.score_type
                           or 'prog_main' in gen_tv_cfg.score_type
                           )
        for est_round in cf_cfg.est_rounds:
            if est_round == 'regular':
                train_df, predict_df = tree_df, fill_y_df
            else:
                train_df = centering_data_for_round(mcf_, fill_y_df, additional=True)
                predict_df = centering_data_for_round(mcf_, tree_df, additional=True)

            scores_main_dc, scores_version_by_main = tv_scores(train_df=train_df,
                                                               predict_df=predict_df,
                                                               forest_dict=None,
                                                               int_cfg=mcf_.int_cfg,
                                                               gen_cfg=gen_cfg,
                                                               gen_tv_cfg=gen_tv_cfg,
                                                               var_cfg=var_cfg,
                                                               data_train_dict=mcf_.data_train_dict,
                                                               var_x_type=mcf_.var_x_type,
                                                               boot=cf_cfg.boot,
                                                               first_use=est_round == 'regular',
                                                               predict=False,
                                                               )

            tv_scores_main_dc_list.append(scores_main_dc)
            tv_scores_version_by_round.append(scores_version_by_main)

            if scores_main_dc is not None:
                if est_round == 'regular':
                    if main_scores_yes:
                        var_cfg.x_name_tv = [*var_cfg.x_name_tv, *scores_main_dc.names]

                    fill_y_df = concat([fill_y_df.reset_index(drop=True),
                                        scores_main_dc.scores_df.reset_index(drop=True),
                                        ],
                                       axis=1,
                                       )
                else:
                    tree_df = concat([tree_df.reset_index(drop=True),
                                      scores_main_dc.scores_df.reset_index(drop=True),
                                      ],
                                     axis=1,
                                     )
                scores_main_dc.scores_df = None

        if (not gen_tv_cfg.score_version_local
                and ('prop_version' in gen_tv_cfg.score_type
                     or 'prog_version' in gen_tv_cfg.score_type)):
            mcf_.gen_tv_cfg.scores_version_list = tv_scores_version_by_round
    else:
        tv_scores_main_dc_list = None
        tv_scores_version_by_round = None

    if (folds := int(np.ceil(obs / cf_cfg.chunks_maxsize))) > 1:
        index_tr, index_y = tree_df.index.to_numpy(copy=True), fill_y_df.index.to_numpy(copy=True)
        rng = np.random.default_rng(seed=seed)
        rng.shuffle(index_tr)
        rng.shuffle(index_y)
        index_folds_tr = np.array_split(index_tr, folds)
        index_folds_y = np.array_split(index_y, folds)
    else:
        index_folds_tr = index_folds_y = None
    # Similar quantity is defined in mcf_init, but without accounting
    # for common support.
    cf_cfg.folds = folds
    for splits in range(folds):
        if folds > 1:
            tree_fold_df = tree_df.loc[index_folds_tr[splits]]
            fill_y_fold_df = fill_y_df.loc[index_folds_y[splits]]
        else:
            tree_fold_df, fill_y_fold_df = tree_df, fill_y_df
        for round_ in cf_cfg.est_rounds:
            reg_round = round_ == 'regular'
            if mcf_.gen_tv_cfg.yes and mcf_.gen_tv_cfg.addscores and main_scores_yes:
                tv_scores_main_dc = (tv_scores_main_dc_list[0] if reg_round
                                     else tv_scores_main_dc_list[1]
                                     )
            else:
                tv_scores_main_dc = None
            if p_ba_cfg.yes:  # Bias adjustment
                if reg_round:
                    if folds > 1:
                        prog_dat, prop_dat, x_ba_dat = get_ba_data_train(
                            idx_sub=index_folds_y[splits],
                            idx=fill_y_df.index,
                            prog=prog_r, prop=prop_r, x_ba=x_r,
                            )
                    else:
                        prog_dat, prop_dat, x_ba_dat = prog_r, prop_r, x_r
                else:
                    if folds > 1:
                        prog_dat, prop_dat, x_ba_dat = get_ba_data_train(
                            idx_sub=index_folds_tr[splits],
                            idx=tree_df.index, prog=prog_a, prop=prop_a, x_ba=x_a,
                            )
                    else:
                        prog_dat, prop_dat, x_ba_dat = prog_a, prop_a, x_a
            else:
                prog_dat = prop_dat = x_ba_dat = None

            if not reg_round:
                # Reverse training and fill_with_y_file
                tree_fold_df, fill_y_fold_df = efficient_iate(mcf_, fill_y_fold_df, tree_fold_df,
                                                              summary=False,
                                                              )
                tree_fold_df = centering_data_for_round(mcf_, tree_fold_df, additional=True)
                fill_y_fold_df = centering_data_for_round(mcf_, fill_y_fold_df, additional=True)

            cf_cfg.subsample_share_eval = sub_size_eval(
                len(fill_y_fold_df), cf_cfg.subsample_factor_eval, cf_cfg.subsample_share_forest,
                getattr(cf_cfg, 'subsample_power_eval', 0.85),
                )
            # Data preparation and stats II (regular, efficient IATE)
            tree_fold_df, mcf_.var_cfg = mcf_fo_data.nn_matched_outcomes(
               mcf_, tree_fold_df, print_out=reg_round and splits == 0,
               )
            # Estimate forest structure (regular, efficient IATE)
            if gen_cfg.with_output:
                print(f'\nBuilding {splits+1} / {folds} forests, {round_}')
            keep_oob = cf_cfg.vi_oob_yes and gen_cfg.with_output and reg_round and splits == 0
            forest, x_name_mcf, report_ = build_forest(mcf_, tree_fold_df, keep_oob=keep_oob)

            if reg_round and splits == 0:
                cf_cfg.x_name_mcf = x_name_mcf
            # Variable importance  ONLY REGULAR
            if keep_oob:
                time_start = time()
                mcf_vi.variable_importance(mcf_, tree_fold_df, forest, x_name_mcf)
                time_vi = time() - time_start
            else:
                time_vi = 0
            forest = mcf_fo_asdict.delete_data_from_forest(forest)
            # Fill tree with outcomes(regular, , efficient IATE)
            if gen_cfg.with_output:
                print(f'Filling {splits+1} / {folds} forests, {round_}')

            forest, _, share_merged = mcf_fo_add.fill_trees_with_y_indices_mp(mcf_, fill_y_fold_df,
                                                                              forest,
                                                                              )    # Fill
            forest_dic = mcf_fo_add.train_save_data(mcf_, fill_y_fold_df, forest,
                                                    prog_dat=prog_dat, prop_dat=prop_dat,
                                                    x_ba_dat=x_ba_dat,
                                                    tv_scores_dc=tv_scores_main_dc,
                                                    )
            if iv_donor_column is not None:
                forest_dic['iv_donor_ids'] = fill_y_fold_df[iv_donor_column].to_numpy(copy=True)
            if p_ba_cfg.yes:
                forest_dic['ba_feature_map'] = ba_feature_maps[round_]
                forest_dic['ba_ridge_multipliers'] = ba_feature_maps[round_].ridge_multipliers
                residuals = ba_feature_maps[round_].residuals
                if residuals is not None and folds > 1:
                    source_index = fill_y_df.index if reg_round else tree_df.index
                    chunk_index = (index_folds_y[splits] if reg_round
                                   else index_folds_tr[splits])
                    residual_rows = source_index.get_indexer(chunk_index)
                    if len(residual_rows) != len(fill_y_fold_df) or np.any(residual_rows < 0):
                        raise ValueError('Cannot align residuals with forest outcomes.')
                    residuals = residuals[residual_rows]
                forest_dic['ba_residuals'] = residuals
                if ba_feature_maps[round_].residual_info.get('version_cells'):
                    forest_dic['ba_residuals_by_version'] = True
            if tv_scores_version_by_round is not None:
                scores_version = tv_scores_version_by_round[0 if reg_round else 1]
                if scores_version is not None:
                    if folds > 1:
                        # Use the original chunk order, before matching resets dataframe indices.
                        source_index = fill_y_df.index if reg_round else tree_df.index
                        chunk_index = (index_folds_y[splits] if reg_round
                                       else index_folds_tr[splits]
                                       )
                        score_rows = source_index.get_indexer(chunk_index)
                        if len(score_rows) != len(fill_y_fold_df) or np.any(score_rows < 0):
                            raise ValueError('Cannot align version scores with forest outcomes.')
                        forest_dic['tv_score_rows'] = score_rows
                    else:
                        forest_dic['tv_score_rows'] = None

            forest_list = mcf_fo_add.save_forests_in_cf_cfg(forest_dic, forest_list, splits, folds,
                                                            reg_round,
                                                            eff_any=gen_cfg.any_eff,
                                                            )
            if gen_cfg.with_output:
                if reg_round and splits == 0:
                    report = report_
                    report['share_leaf_merged'] = share_merged
            else:
                report = None
            if gen_cfg.with_output and gen_cfg.verbose and mcf_.int_cfg.memory_print:
                print_mememory_statistics(gen_cfg, 'Forest Building: End of forests loop.')

    if p_ba_cfg.yes:
        # Forest dictionaries retain only their aligned cache; avoid a second full-round copy.
        for feature_map in ba_feature_maps.values():
            feature_map.residuals = None
    return cf_cfg, p_ba_cfg, forest_list, time_vi, report


def build_forest(mcf_: 'ModifiedCausalForest',
                 tree_df: DataFrame, *,
                 keep_oob: bool = True,
                 ) -> tuple[list, list, dict]:
    """Build MCF (not yet populated by w and outcomes)."""
    int_cfg, gen_cfg = mcf_.int_cfg, mcf_.gen_cfg
    cuda, cython = int_cfg.cuda, int_cfg.cython
    bigdata_train = int_cfg.bigdata_train

    use_tqdm, output_clean = mcf_gp.tqdm_setup(tqdm, gen_cfg.with_output and gen_cfg.verbose)

    if int_cfg.no_ray_in_forest_building and int_cfg.mp_use_old_ray:
        raise RuntimeError('no_ray_in_forest_building=True conflicts with mp_use_old_ray=True.')

    (x_name, x_type, x_values, cf_cfg, pen_mult, data_np, y_i, y_nn_i, x_i, x_ind, x_ai_ind, d_i,
     w_i, (cluster_codes, n_clusters), d_grid_i,
     ) = mcf_fo_data.prepare_data_for_forest(mcf_, tree_df, panel_sampling=gen_cfg.panel_in_rf)
    tree_data = {'data_np': data_np, 'cluster_codes': cluster_codes}

    if gen_cfg.mp_parallel < 1.5:
        maxworkers = 1
    else:
        if gen_cfg.mp_automatic:
            maxworkers = find_no_of_workers(gen_cfg.mp_parallel, gen_cfg.sys_share,
                                            zero_tol=int_cfg.zero_tol,
                                            )
        else:
            maxworkers = gen_cfg.mp_parallel

    print_runtime_info(gen_cfg, int_cfg, maxworkers, txt_method='build forest')

    forest = [None for _ in range(cf_cfg.boot)]

    # Initialise save seeds for forest computation
    child_seeds = np.random.SeedSequence(1233456).spawn(cf_cfg.boot)

    kw_tree = {'y_i': y_i, 'y_nn_i': y_nn_i, 'x_i': x_i, 'd_i': d_i, 'd_grid_i': d_grid_i,
               'n_clusters': n_clusters, 'w_i': w_i, 'x_type': x_type, 'x_values': x_values,
               'x_ind': x_ind, 'x_ai_ind': x_ai_ind, 'gen_cfg': gen_cfg, 'cf_cfg': cf_cfg,
               'ct_cfg': mcf_.ct_cfg, 'pen_mult': pen_mult, 'cuda': cuda, 'cython': cython,
               'bigdata_train': bigdata_train, 'keep_oob': keep_oob,
               }
    if maxworkers == 1:
        iterator = range(cf_cfg.boot)
        if use_tqdm:
            iterator = tqdm(iterator, total=cf_cfg.boot, desc='Building trees', leave=False,
                            dynamic_ncols=True,
                            )
        for idx in iterator:
            forest[idx] = build_tree_mcf(**tree_data,
                                         **kw_tree,
                                         boot=idx, seedseq=child_seeds[idx],
                                         zero_tol=int_cfg.zero_tol,
                                         )
            mcf_gp.progress_clean_memory(output=output_clean, current_idx=idx+1, total=cf_cfg.boot)
    else:
        if int_cfg.mp_use_old_ray:
            if ray is None or ray_build_tree_mcf is None:
                raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                                  'Install ray or use the new backend with mp_use_old_ray=False.'
                                  )
            ray_err_txt='Ray did not start in forest building.'
            if not ray.is_initialized():
                ray_is_running, _ = mcf_ray.init_ray_with_fallback(
                    maxworkers, gen_cfg,
                    mem_object_store=int_cfg.mem_object_store_1,
                    mem_object_store_2=int_cfg.mem_object_store_2,
                    ray_err_txt=ray_err_txt,
                    )
            else:
                ray_is_running = True

            if ray_is_running:
                if int_cfg.mem_object_store_1 is not None:
                    mcf_ray.print_object_store(gen_cfg, int_cfg.mem_object_store_1)

                tree_data_ref = mcf_ray.ray_put_all(tree_data)

                still_running = [ray_build_tree_mcf.remote(tree_data_ref,
                                                           kw_tree=kw_tree,
                                                           boot=boot, seedseq=child_seeds[boot],
                                                           zero_tol=int_cfg.zero_tol,
                                                           )
                                 for boot in range(cf_cfg.boot)
                                 ]
                jdx = 0
                pbar = (tqdm(total=cf_cfg.boot, desc='Building trees', leave=False,
                             dynamic_ncols=True)
                        if use_tqdm else None
                        )
                try:
                    while len(still_running) > 0:
                        finished, still_running = ray.wait(still_running, num_returns=1)
                        finished_res = ray.get(finished)
                        for ret_all_i in finished_res:
                            iix = ret_all_i[0]
                            forest[iix] = ret_all_i[1]
                            jdx += 1
                            if pbar is not None:
                                pbar.update(1)
                            mcf_gp.progress_clean_memory(output=output_clean, current_idx=jdx,
                                                         total=cf_cfg.boot, clean_mem=True,
                                                         )
                finally:
                    if pbar is not None:
                        pbar.close()
                (tree_data_ref, finished_res, finished  # pylint: disable=unbalanced-tuple-unpacking
                 ) = mcf_ray.ray_del_refs(tree_data_ref,
                                          f1=finished_res, f2=finished,
                                          mp_ray_del=int_cfg.mp_ray_del,
                                          )
            else:
                iterator = range(cf_cfg.boot)
                if use_tqdm:
                    iterator = tqdm(iterator, total=cf_cfg.boot,
                                    desc='Building trees', leave=False,
                                    dynamic_ncols=True,
                                    )
                for idx in iterator:
                    forest[idx] = build_tree_mcf(
                        **tree_data, **kw_tree,
                        boot=idx, seedseq=child_seeds[idx],
                        zero_tol=int_cfg.zero_tol,
                        )
                    mcf_gp.progress_clean_memory(output=output_clean,
                                                 current_idx=idx + 1,
                                                 total=cf_cfg.boot,
                                                 )
        else:
            ray_remote_kwargs = {'num_cpus': 1, 'max_retries': 2,}  # Config for single ray worker
            executor = make_forest_executor(int_cfg=int_cfg,
                                            maxworkers=maxworkers,
                                            memmap_min_bytes=int_cfg.mp_memmap_min_bytes,
                                            joblib_backend_large='loky',
                                            temp_dir=int_cfg.mp_memmap_dir,
                                            cleanup_on_shutdown=True,  # for joblib
                                            ray_err_txt='Ray did not start in forest building',
                                            ray_init_kwargs=None,
                                            ray_remote_kwargs=ray_remote_kwargs,
                                            )
            try:
                forest = build_forest_parallel(executor=executor,
                                               tree_data=tree_data,
                                               kw_tree=kw_tree,
                                               child_seeds=child_seeds,
                                               cf_cfg=cf_cfg,
                                               int_cfg=int_cfg,
                                               gen_cfg=gen_cfg,
                                               forest=forest,
                                               maxworkers=maxworkers,
                                               )
            finally:
                executor.shutdown()

    # find best forest given the saved oob values
    forest_final, m_n_final = best_m_n_min_alpha_reg(forest, gen_cfg, cf_cfg)
    del forest    # Free memory
    # Describe final forest
    if gen_cfg.with_output:
        report = mcf_fo_add.describe_forest(forest_final, m_n_final,
                                            mcf_.var_cfg, cf_cfg, gen_cfg, pen_mult=pen_mult,
                                            summary=True,
                                            )
    else:
        report = None

    # x_name: List. Order of x_name as used by tree building
    return forest_final, x_name, report


def build_forest_parallel(*, executor: ParallelExecutor,
                          tree_data: dict[str, NDArray[Any] | None],
                          kw_tree: dict[str, Any],
                          child_seeds: list[Any],
                          cf_cfg: Any,
                          int_cfg: Any,
                          gen_cfg: Any,
                          forest: list[Any],
                          maxworkers: int=1,
                          ) -> list[Any]:
    """Build forest with backend-agnostic parallel tools and progress updates."""
    tree_data_handle = executor.put_shared(tree_data, name='tree_build_data')

    tasks = [TaskSpec(func=build_tree_mcf_backend,
                      kwargs={'tree_data': tree_data_handle,
                              'kw_tree': kw_tree,
                              'boot': boot,
                              'seedseq': child_seeds[boot],
                              'zero_tol': int_cfg.zero_tol,
                              },
                      name=f'tree_{boot}',)
             for boot in range(cf_cfg.boot)
             ]
    batch_size = batch_size_fct(no_batches=int_cfg.mp_batches,
                                no_workers=maxworkers, no_tasks=len(tasks),
                                )
    use_tqdm, output_clean = mcf_gp.tqdm_setup(tqdm, gen_cfg.with_output and gen_cfg.verbose)

    pbar = (tqdm(total=cf_cfg.boot, desc='Building trees', leave=False, dynamic_ncols=True)
            if use_tqdm else None
            )
    jdx = 0
    try:
        for task_batch in batched_tasks(tasks, batch_size=batch_size):
            batch_results = executor.map(task_batch)

            for ret_all_i in batch_results:
                forest[jdx] = ret_all_i
                jdx += 1
                if pbar is not None:
                    pbar.update(1)
                mcf_gp.progress_clean_memory(output=output_clean,
                                             current_idx=jdx, total=cf_cfg.boot, clean_mem=True,
                                             )
    finally:
        if pbar is not None:
            pbar.close()

    return forest


def build_tree_mcf_backend(*, tree_data: dict[str, NDArray[Any] | None],
                           kw_tree: dict[str, Any],
                           boot: int,
                           seedseq: np.random.SeedSequence | int | None,
                           zero_tol: float,
                           ) -> list[dict]:
    """Build trees for one subsampling draw using the shared construction data."""
    return build_tree_mcf(**tree_data, **kw_tree, boot=boot, seedseq=seedseq, zero_tol=zero_tol)


def _ray_build_tree_mcf_impl(tree_data: dict[str, NDArray[Any] | None], *,
                             kw_tree: dict[str, Any], boot: int,
                             seedseq: np.random.SeedSequence | int | None = None,
                             zero_tol: float = 1e-10,
                             ) -> tuple[int, list[dict]]:
    """Return the draw number with the result for the legacy Ray backend."""
    tree = build_tree_mcf_backend(tree_data=tree_data, kw_tree=kw_tree, boot=boot,
                                  seedseq=seedseq, zero_tol=zero_tol)
    return boot, tree


ray_build_tree_mcf = ray.remote(_ray_build_tree_mcf_impl) if ray is not None else None


def build_tree_mcf(data_np: NDArray[np.floating], *,
                   y_i: int, y_nn_i: NDArray[np.intp],
                   x_i: NDArray[np.intp],
                   d_i: int, d_grid_i: int | None,
                   cluster_codes: NDArray[np.signedinteger] | None, n_clusters: int,
                   w_i: int | None,
                   x_type: NDArray[np.int8],
                   x_values: list[list],
                   x_ind: NDArray[np.intp],
                   x_ai_ind: NDArray[np.intp] | list[int],
                   gen_cfg: 'GenCfg', cf_cfg: 'CfCfg', ct_cfg: 'CtGrid',
                   boot: int, pen_mult: float | np.floating, cuda: bool, cython: bool,
                   bigdata_train: bool = False, keep_oob: bool = True,
                   seedseq: np.random.SeedSequence | int | None = None,
                   zero_tol: float = 1e-10,
                   ) -> list[dict]:
    """Build single trees for all values of tuning parameters.

    Parameters
    ----------
    data_np : Numpy 2D array. Data.
    y_i : Position of Outcome in DATA.
    y_nn_i: Position of Matched outcomes.
    x_i : Position of Covariates.
    d_i : Position of Treatment.
    d_grid_i: Position of discretized treatments (continuous case)
    cluster_codes : Dense integer cluster codes in construction-row order, or None.
    n_clusters : Number of distinct clusters in this construction sample.
    x_type : List of INT. Type of variable: 0,1,2
    x_values: List of lists. Values of variable (if few or categorical)
    x_ind : List of INT. Identifier of variables
    x_ai_ind : List of INT. 1 if variable is included in every split
    ...dict : Dict. Control parameters
    boot : INT. Counter for bootstrap replication (currently not used)
    ....
    cuda : Boolean. If True, use CUDA for MSE calculations (if available).
    cython : Boolean. Use Cython for speed gains.

    Returns
    -------
    tree_all : Dict (m_grid x N_min_grid x alpha_grid) with trees for all
               values of tuning parameters
    """
    # split data into OOB and tree data
    n_obs = data_np.shape[0]
    # Random number initialisation. This seeds rnd generator within process.
    if seedseq is None:
        rng = np.random.default_rng(seed=(10+boot)**2+121)
    else:
        rng = np.random.default_rng(seed=seedseq)
    if cluster_codes is not None:
        n_train = round(n_clusters * cf_cfg.subsample_share_forest)
        selected = np.zeros(n_clusters, dtype=bool)
        selected[rng.choice(n_clusters, size=n_train, replace=False)] = True
        in_sample = selected[cluster_codes]
        indices = np.flatnonzero(in_sample)
        indices_oob = np.flatnonzero(~in_sample)
    else:
        n_train = round(n_obs * cf_cfg.subsample_share_forest)
        indices = rng.choice(n_obs, size=n_train, replace=False)
        indices_oob = np.delete(np.arange(n_obs), indices, axis=0)
    tree_empty = mcf_fo_asdict.make_default_tree_dict(np.min(cf_cfg.n_min_values), len(x_i),
                                                      indices, indices_oob,
                                                      bigdata_train=bigdata_train,
                                                      )
    # build trees for all m,n combinations
    grid_for_m = mcf_gp.check_if_iterable(cf_cfg.m_values)
    grid_for_n_min = mcf_gp.check_if_iterable(cf_cfg.n_min_values)
    grid_for_alpha_reg = mcf_gp.check_if_iterable(cf_cfg.alpha_reg_values)
    tree_all = [None for _ in range(len(grid_for_m) * len(grid_for_n_min) * len(grid_for_alpha_reg))
                ]
    j = 0
    for m_idx in grid_for_m:
        for n_min in grid_for_n_min:
            for alpha_reg in grid_for_alpha_reg:
                tree_all[j] = build_single_tree(data_np,
                                                y_i=y_i, y_nn_i=y_nn_i, d_i=d_i, d_grid_i=d_grid_i,
                                                x_i=x_i, w_i=w_i, x_type=x_type, x_values=x_values,
                                                x_ind=x_ind, x_ai_ind=x_ai_ind, cf_cfg=cf_cfg,
                                                gen_cfg=gen_cfg, ct_grid_nn_val=ct_cfg.grid_nn_val,
                                                mmm=m_idx, n_min=n_min, alpha_reg=alpha_reg,
                                                tree_dict_global=tree_empty, keep_oob=keep_oob,
                                                pen_mult=pen_mult, rng=rng, cuda=cuda,
                                                cython=cython, zero_tol=zero_tol,
                                                )
                j += 1

    return tree_all


def build_single_tree(data: NDArray[np.float64], *,
                      y_i: int,
                      y_nn_i: NDArray[np.intp],
                      d_i: int,
                      d_grid_i: int | None,
                      x_i: NDArray[np.intp],
                      w_i: int | None,
                      x_type: NDArray[np.int8],
                      x_values: list[list[float | int | np.floating | np.integer]],
                      x_ind: NDArray[np.intp],
                      x_ai_ind: NDArray[np.intp] | list[int],
                      cf_cfg: 'CfCfg', gen_cfg: 'GenCfg',
                      ct_grid_nn_val: list,
                      mmm: int,
                      n_min: int,
                      alpha_reg: float,
                      tree_dict_global: dict,
                      pen_mult: float,
                      rng: np.random.Generator,
                      cuda: bool,
                      cython: bool,
                      keep_oob: bool = True,
                      zero_tol: float = 1e-10,
                      ) -> dict:
    """Build single tree given random sample split.

    Parameters
    ----------
    data : Nympy array. Training data
    data_oob : Numpy array. OOB data
    y_i : Int. Position of y in numpy array.
    y_nn_i : List. Position of y_nn in numpy array.
    d_i : Int. Position of d in numpy array.
    d_i_grid: Int. Position of d_grid in numpy array.
    x_i : List. Position of x in numpy array.
    x_type : NDArray[np.int8]. Type of covariate (0,1,2).
    x_values: List of lists. Values of covariate (if not too many)
    x_ind : List. Postion of covariate in x for easy reference.
    x_ai_ind : List. Postion of covariate always-in in x for easy reference.
    cf_cfg : CfCfg dataclass. Parameters.
    gen_cfg : GenCfg dataclass. Parameters.
    m : INT. Number of covariates to be included.
    n_min : Int. Minimum leaf size.
    alpha_reg : Float. alpha regularity.
    tree_dict : Dict. Initial tree.
    pen_mult : Float. Multiplier of penalty.
    rng : Default random number generator object.
    cuda : Boolean. If True, use CUDA for MSE calculations (if available).
    cython : Boolean. Use Cython for speed gains.

    Returns
    -------
    tree_dict : Dictionary. Final tree.
    """
    # leaf_info_int[:, 0] = leaf_ids
    # leaf_info_int 0: ID of leaf
    #               1: ID of parent (or -1 for root)
    #               2: ID of left daughter (values <=, cats of values
    #                                                  included in Prime)
    #               3: ID of right daughter (values >, cats of values
    #                                                  not included in Prime)
    #               4: Index of splitting variable to go to daughter
    #               5: Type of splitting variable to go to daughter
    #                   (Ordered or categorical)
    #               6: 1: Terminal leaf. 0: To be split again.
    #               7: 2: Active leaf (to be split again); 0: Already split
    #                  1: Terminal leaf.
    #               8: Leaf size of training data in leaf
    #               9: Leaf size of OOB data in leaf
    # leaf_info_float = -np.ones((leaves_max, max_cols_float),dtype=np.float64)
    # leaf_info_float[:, 0] = leaf_ids
    # leaf_info_float 0: ID of leaf
    #                 1: Cut-of value of ordered variables
    #                 2: OOB value of leaf
    # causal_tree_empty_dic = {
    # 'leaf_info_int': leaf_info_int, 2dnarray with leaf info, integers
    # 'leaf_info_float': leaf_info_float, 2dnarray, with leaf info for floats
    # 'cats_prime': cats_prime, list, prime value for categorical features
    # 'oob_indices': indices_oob, 1D ndarray, indices of tree-specific OOB data
    # 'train_data_list': indices_train,
    #          Indices of data needed during tree building, will be removed use
    # 'oob_data_list': indices_oob,
    # Indices of oob data needed during tree building, will be removed afteruse
    # 'fill_y_indices_list': None,
    #      list (dim: # of leaves) of leaf-specific indices (to be filled after
    #      forest building) - for terminal leaves only

    tree_dict = deepcopy(tree_dict_global)
    leaf_ids = tree_dict['leaf_info_int'][:, 0]
    next_leaf_id = 1  # First unused node ID; node 0 is the root.
    for leaf_idx, idx in enumerate(leaf_ids):
        if leaf_idx != idx:
            raise ValueError('ID in Tree differes from position of leaf in '
                             'tree. Something went totally wrong.')
        if tree_dict['leaf_info_int'][leaf_idx, 7] != 2:  # Leaf not to split
            continue

        data_leaf = data[tree_dict['train_data_list'][leaf_idx], :]
        data_oob_leaf = data[tree_dict['oob_data_list'][leaf_idx], :]

        (terminal, split_var_i, split_type, split_n_l, split_n_r, split_leaf_l,
         split_leaf_r, split_leaf_oob_l, split_leaf_oob_r, split_n_oob_l,
         split_n_oob_r, split_value) = mcf_fo_split.next_split(data_leaf, data_oob_leaf,
                                                               y_i=y_i, y_nn_i=y_nn_i, d_i=d_i,
                                                               d_grid_i=d_grid_i, x_i=x_i, w_i=w_i,
                                                               x_type=x_type, x_values=x_values,
                                                               x_ind=x_ind, x_ai_ind=x_ai_ind,
                                                               cf_cfg=cf_cfg, gen_cfg=gen_cfg,
                                                               ct_grid_nn_val=ct_grid_nn_val,
                                                               mmm=mmm, n_min=n_min,
                                                               alpha_reg=alpha_reg,
                                                               pen_mult=pen_mult, rng=rng,
                                                               cuda=cuda, cython=cython,
                                                               zero_tol=zero_tol,
                                                               )
        if terminal:
            leaf_id_daughters = None
        else:
            leaf_id_daughters = leaf_ids[next_leaf_id:next_leaf_id + 2]
            if len(leaf_id_daughters) < 2:
                raise RuntimeError('Not enough daughter leaves available for further splitting: '
                                   f'\n{leaf_id_daughters=:}'
                                   f'\n{next_leaf_id=:}'
                                   f'\n{leaf_ids=:}'
                                   f'\n{leaf_idx=:}'
                                   )
            next_leaf_id += 2

        tree_dict = mcf_fo_split.update_tree(data_oob_leaf, tree_dict,
                                             parent_idx=leaf_idx, split_var_i=split_var_i,
                                             split_type=split_type, split_value=split_value,
                                             split_n_l=split_n_l, split_n_r=split_n_r,
                                             split_leaf_l=split_leaf_l, split_leaf_r=split_leaf_r,
                                             split_leaf_oob_l=split_leaf_oob_l,
                                             split_leaf_oob_r=split_leaf_oob_r,
                                             split_n_oob_l=split_n_oob_l,
                                             split_n_oob_r=split_n_oob_r, terminal=terminal,
                                             leaf_id_daughters=leaf_id_daughters, d_i=d_i, w_i=w_i,
                                             d_grid_i=d_grid_i, y_nn_i=y_nn_i, y_i=y_i,
                                             ct_grid_nn_val=ct_grid_nn_val, gen_cfg=gen_cfg,
                                             cf_cfg=cf_cfg, rng=rng, cuda=cuda, cython=cython,
                                             zero_tol=zero_tol,
                                             )
    # All candidates for this draw use the same OOB observations for permutation importance.
    tree_dict['oob_indices'] = tree_dict_global['oob_indices'] if keep_oob else None
    tree_dict = mcf_fo_asdict.cut_back_empty_cells_tree(
        tree_dict, keep_oob_leaves=keep_oob and gen_cfg.d_type == 'continuous',
        )

    return tree_dict


def best_m_n_min_alpha_reg(forest: list[list[dict[str, Any]]],
                          gen_cfg: 'GenCfg',
                          cf_cfg: 'CfCfg',
                          ) -> tuple[list[dict[str, Any]], list[int | float]]:
    """Get best forest for the tuning parameters m_try, n_min, alpha_reg."""
    grid_for_m = mcf_gp.check_if_iterable(cf_cfg.m_values)
    grid_for_n_min = mcf_gp.check_if_iterable(cf_cfg.n_min_values)
    grid_for_alpha_reg = mcf_gp.check_if_iterable(cf_cfg.alpha_reg_values)
    m_n_min_ar_combi = []
    for m_idx in grid_for_m:
        for n_min in grid_for_n_min:
            for alpha_reg in grid_for_alpha_reg:
                m_n_min_ar_combi.append([m_idx, n_min, alpha_reg])
    dim_m_n_min_ar = len(grid_for_m) * len(grid_for_n_min) * len(grid_for_alpha_reg)
    if (dim_m_n_min_ar) > 1:       # Find best of trees
        mse_oob = np.zeros(dim_m_n_min_ar)
        trees_without_oob = np.zeros(dim_m_n_min_ar)
        for trees_m_n_min_ar in forest:
            for j, tree in enumerate(trees_m_n_min_ar):
                weight_total = weight_valid = 0.0
                tree_mse = 0.0

                for leaf_no, leaf_int in enumerate(tree['leaf_info_int']):
                    if leaf_int[7] != 1:
                        continue

                    leaf_float_2 = tree['leaf_info_float'][leaf_no, 2]
                    oob_weight = tree['leaf_info_float'][leaf_no, 3]
                    if not np.isfinite(oob_weight) or oob_weight < 0:
                        raise ValueError('OOB aggregation weights must be finite and nonnegative.')

                    weight_total += float(oob_weight)
                    if oob_weight > 0 and np.isfinite(leaf_float_2):
                        weight_valid += float(oob_weight)
                        tree_mse += oob_weight * leaf_float_2

                if weight_valid <= 0:
                    trees_without_oob[j] += 1
                    continue

                if weight_valid < weight_total:
                    tree_mse = (tree_mse / weight_valid) * weight_total

                mse_oob[j] += tree_mse

        if np.any(trees_without_oob > 0):
            for j, trees_without_oob_j in enumerate(trees_without_oob):
                if trees_without_oob_j >= cf_cfg.boot:
                    mse_oob[j] = np.inf
                elif trees_without_oob_j > 0:
                    mse_oob[j] *= cf_cfg.boot / (cf_cfg.boot - trees_without_oob_j)

        # Change value of mse to infinity if OOB-based mse could not be computed
        mse_oob[~np.isfinite(mse_oob)] = np.inf

        if not np.any(np.isfinite(mse_oob)):
            raise RuntimeError('No finite OOB criterion is available for any '
                               'tuning-parameter combination.'
                               )
        min_i = np.argmin(mse_oob)
        mse_oob = mse_oob / cf_cfg.boot
        cf_cfg.n_min_values = mcf_gp.check_if_iterable(cf_cfg.n_min_values)
        cf_cfg.m_values = mcf_gp.check_if_iterable(cf_cfg.m_values)
        cf_cfg.alpha_reg_values = mcf_gp.check_if_iterable(cf_cfg.alpha_reg_values)
        if gen_cfg.with_output:
            txt = '\n' * 2 + '-' * 100
            txt += ('\nOOB MSE (without penalty) for M_try, minimum leafsize and alpha_reg '
                    'combinations'
                    '\nNumber of vars / min. leaf size / alpha reg. / OOB value. Trees without OOB'
                    '\n'
                    )
            j = 0
            for m_idx in cf_cfg.m_values:
                for n_min in cf_cfg.n_min_values:
                    for alpha_reg in cf_cfg.alpha_reg_values:
                        txt += (f'\n{m_idx:>12} {n_min:>12} {alpha_reg:15.3f} {mse_oob[j]:8.3f}'
                                f' {trees_without_oob[j]:4.0f}'
                                )
                        j += 1
            txt += (f'\nMinimum OOB MSE:     {mse_oob[min_i]:7.3f}'
                    f'\nNumber of variables: {m_n_min_ar_combi[min_i][0]}'
                    f'\nMinimum leafsize:    {m_n_min_ar_combi[min_i][1]}'
                    f'\nAlpha regularity:    {m_n_min_ar_combi[min_i][2]}'
                    )
            txt += '\n' + '-' * 100
            mcf_ps.print_mcf(gen_cfg, txt, summary=True)
        forest_final = [trees_m_n_min[min_i] for trees_m_n_min in forest]
        m_n_min_ar_opt = m_n_min_ar_combi[min_i]
    else:       # Find best of trees
        forest_final = [trees_m_n_min_ar[0] for trees_m_n_min_ar in forest]
        m_n_min_ar_opt = m_n_min_ar_combi[0]

    return forest_final, m_n_min_ar_opt


def efficient_iate(mcf_: 'ModifiedCausalForest',
                   fill_y_df: DataFrame,
                   tree_df: DataFrame,
                   summary: bool = False
                   ) -> tuple[DataFrame, DataFrame]:
    """Get more efficient iates (switch role of samples)."""
    if mcf_.gen_cfg.with_output and mcf_.gen_cfg.verbose:
        mcf_ps.print_mcf(mcf_.gen_cfg,
                         '\nSecond round of estimation to get more efficient effects',
                         summary=summary
                         )
    # Switch the role of the subsamples
    fill_y_df, tree_df = tree_df, fill_y_df

    return tree_df, fill_y_df
