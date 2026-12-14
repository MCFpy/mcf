"""
Created on Tue Mar 31 14:05:57 2026.

@author: MLechner

# -*- coding: utf-8 -*-

Contains main level files for the two different ways of computing effects (with full and sequential
weight matrix).
"""
from contextlib import ExitStack
from copy import copy, deepcopy
from time import time
from typing import Any, TYPE_CHECKING
from types import SimpleNamespace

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

import mcf.mcf_effect_helpers as he
from mcf import mcf_cuda
from mcf import mcf_version_inference as mcf_vi
from mcf.mcf_ate import ate_est
from mcf.mcf_ate_low_memory import ate_weights, ate_estimate_pot
from mcf.mcf_bias_adjustment import predict_ba_arrays
from mcf.mcf_estimation import aggregate_pots
from mcf.mcf_gate import bgate_est, gate_est
from mcf.mcf_gate_low_memory import (bgate_est_low_memory, gate_weights, gate_estimate_pot,
                                     prepare_gate_context,
                                     )
from mcf.mcf_general import progress_clean_memory, split_dataframe, tqdm_setup
from mcf.mcf_general_sys import find_no_of_workers, print_mememory_statistics
from mcf.mcf_iate import IateCudaSession, iate_est_mp
from mcf.mcf_qiate import qiate_est
from mcf.mcf_versions import (fit_tv_feature_spec, transform_x_tv,
                               predict_version_scores,
                               )
from mcf.mcf_print_stats import print_mcf
from mcf.mcf_weight import get_weights_mp, StreamedWeightExecutor
from mcf.mcfoptp_parallel_backend_ray_classical import (init_ray_with_fallback, print_object_store,
                                                        ray_del_refs,
                                                        )
from mcf.mcfoptp_parallel_backend_forest_executor import make_forest_executor, map_task_batches
from mcf.mcfoptp_parallel_backends_base import print_runtime_info, SequentialExecutor, TaskSpec

type ArrayLike = NDArray[Any] | None
if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.mcf_init import GenCfg
    from mcf.mcf_effect_helpers import EffParaFlags, EffectDicts
    from mcf.mcf_versions import TvFeatureSpec, TvScores


def effect_with_sequential_weights(mcf_: 'ModifiedCausalForest',
                                   *,
                                   data_df: DataFrame,
                                   forest_dic: dict,
                                   eff_flags: 'EffParaFlags',
                                   effect: 'EffectDicts',
                                   time_: he.TimeState,
                                   round_: str,
                                   idx_round: int,
                                   fold: int,
                                   tv_scores_dc: 'TvScores | None',
                                   ) -> None:   # Dataclasses (effect, time) will be updated
    """Compute IATEs and aggregate forest weights one prediction chunk at a time."""
    gen_cfg, int_cfg, p_cfg = mcf_.gen_cfg, mcf_.int_cfg, mcf_.p_cfg
    use_tqdm, output_clean = tqdm_setup(tqdm, gen_cfg.with_output and gen_cfg.verbose)

    if tv_scores_dc is not None and tv_scores_dc.scores_df is not None:
        data_df = concat((data_df.reset_index(drop=True),
                          tv_scores_dc.scores_df.reset_index(drop=True),
                          ),
                         axis=1,
                         )
    mcf_seq = make_mcf_seq_for_low_memory(mcf_)
    start_time_w = time()
    # Split dataframe in pieces of approximate equal size
    data_df_split, indices_split = split_dataframe(data_df,
                                                   max_chunk_size=mcf_.low_mem_cfg.max_chunksize,
                                                   reset_index=True,
                                                   )
    no_of_chunks = len(data_df_split)
    n_rows = len(data_df)

    # Evaluate each prediction row once and keep fitted score models out of workers.
    ba_predict_full = None
    forest_dic_workers = forest_dic.copy()
    forest_dic_workers.pop('ba_feature_map', None)
    if mcf_.p_ba_cfg.yes:
        feature_map = forest_dic.get('ba_feature_map')
        if feature_map is None:
            raise ValueError('Retrain the forest to prepare effect-specific adjustment targets.')
        ba_blocks: list[ArrayLike] = [None, None, None]
        for rows, data_df_chunk in zip(indices_split, data_df_split):
            blocks = predict_ba_arrays(data_df_chunk, feature_map, p_ba_cfg=mcf_.p_ba_cfg)
            for block_idx, block in enumerate(blocks):
                if block is not None:
                    if ba_blocks[block_idx] is None:
                        ba_blocks[block_idx] = np.empty((n_rows, block.shape[1]), dtype=np.float32)
                    ba_blocks[block_idx][rows, :] = block
        ba_predict_full = (ba_blocks[0], ba_blocks[1], ba_blocks[2])
        del ba_blocks, blocks, block

    # Keep the cache local to this sample, estimation round, and forest fold.
    gen_tv_cfg = mcf_.gen_tv_cfg
    score_type = gen_tv_cfg.score_type or ()
    if isinstance(score_type, str):
        score_type = (score_type,)
    global_tv_scores = (gen_tv_cfg.yes and gen_tv_cfg.addscores
                        and not gen_tv_cfg.score_version_local
                        and ('prop_version' in score_type or 'prog_version' in score_type)
                        )
    tv_scores_pred_full = None
    if global_tv_scores:
        scores_round = gen_tv_cfg.scores_version_round
        if scores_round is None or len(scores_round) != gen_cfg.no_of_treat:
            raise ValueError('Global version scores need one entry per main treatment.')
        if gen_cfg.with_output:
            print_mcf(gen_cfg, '\nPredicting global version scores for IATE, ATE, and GATE.',
                      summary=False)
        start_time_scores = time()
        tv_scores_pred_full = predict_version_scores(data_df, scores_round,
                                                       ps_yes='prop_version' in score_type,
                                                       pg_yes='prog_version' in score_type,
                                                       dtype=np.float64,
                                                       zero_tol=int_cfg.zero_tol,
                                                       )
        if gen_cfg.with_output:
            txt_scores = ('Global version-score prediction completed in '
                          f'{time() - start_time_scores:.2f} seconds.')
            print_mcf(gen_cfg, txt_scores, summary=False)

    gate_context = None
    if p_cfg.gate and (round_ == 'regular' or eff_flags.gate_eff):
        # Precompute bandwidth for continuous Z with the full sample
        gate_context = prepare_gate_context(mcf_seq, data_df=data_df)

    need_iate = p_cfg.iate and (round_ == 'regular' or eff_flags.iate_eff)
    devices = ()
    combined_adjustment = gen_tv_cfg.yes and mcf_.p_ba_cfg.yes
    if int_cfg.cuda and need_iate and n_rows and not combined_adjustment:
        # Joint discrete-treatment cluster SEs use donor-level scores on the CPU.
        clustered = (round_ == 'regular' and p_cfg.iate_se and p_cfg.cluster_std
                     and gen_cfg.d_type == 'discrete'
                     and forest_dic['cl_train_df'].duplicated().any())
        if not clustered:
            devices = mcf_cuda.selected_cuda_devices(getattr(int_cfg, 'cuda_devices', None))
            devices = devices[:len(data_df_split[0])]

    tv_feature_spec = None
    x_tv_pred_full_df = None
    if gen_tv_cfg.yes and need_iate:
        if devices:
            # Every chunk in this fold uses the same dummy columns and score names.
            tv_feature_spec = fit_tv_feature_spec(
                forest_dic['x_tv_train_df'], mcf_.var_cfg, zero_tol=int_cfg.zero_tol,
                score_names=[] if tv_scores_dc is None else tv_scores_dc.names)
        else:
            x_tv_pred_full_df = data_df[mcf_.var_cfg.x_name_tv].copy()

    maxworkers = get_maxworkers(gen_cfg=gen_cfg, zero_tol=int_cfg.zero_tol)
    weight_gen_cfg = None
    if devices:
        # Only the coordinator owns GPU tensors. CPU workers can build the current weight block.
        weight_gen_cfg = copy(mcf_seq.gen_cfg)
        if int_cfg.mp_weights_type != 2:
            maxworkers = min(maxworkers, len(data_df_split[0]))
        weight_gen_cfg.mp_parallel = maxworkers
        weight_gen_cfg.mp_automatic = False
        maxworkers = 1
    if maxworkers > 1 and int_cfg.mp_use_old_ray:
        if ray is None or ray_get_weights_aggregateweights_iate_chunk is None:
            raise ImportError('int_cfg.mp_use_old_ray=True, but ray is not installed. '
                              'Install ray or use the new backend with mp_use_old_ray=False.'
                              )
        if not ray.is_initialized():
            ray_is_running, maxworkers = init_ray_with_fallback(
                maxworkers, gen_cfg,
                mem_object_store=int_cfg.mem_object_store_3,
                mem_object_store_2=int_cfg.mem_object_store_2,
                ray_err_txt='Ray does not start up in weight estimation 1',
                )
            if not ray_is_running:
                maxworkers = 1

    if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
        print_mememory_statistics(gen_cfg, 'Sequential weighting and IATE estimation: Start')

    if gen_cfg.with_output and gen_cfg.verbose:
        if devices:
            device_names = ', '.join(map(str, devices))
            print_mcf(gen_cfg, f'Low-memory IATEs on {device_names}. '
                      f'CPU workers available for forest weights: {weight_gen_cfg.mp_parallel}.',
                      summary=True)
        else:
            print_runtime_info(gen_cfg, int_cfg, maxworkers,
                               txt_method='sequential weights and IATEs')

    w_ate = w_bala = w_gate = None
    pot_iate = pot_iate_var = weights_dic_data = txt_iate = None
    tv_scores_dc_names = None if tv_scores_dc is None else tv_scores_dc.names
    kw_get_weights = {'forest_dic': forest_dic_workers, 'round_': round_, 'mcf_seq': mcf_seq,
                      'eff_flags':eff_flags, 'gate_context': gate_context,
                      'indices_split': indices_split, 'x_tv_pred_full_df': x_tv_pred_full_df,
                      'tv_score_names': tv_scores_dc_names,
                      'tv_scores_pred_full': tv_scores_pred_full,
                      # Named blocks let Joblib memory-map large arrays separately.
                      'ba_predict_full': (None if ba_predict_full is None else
                                          dict(zip(('prog', 'prop', 'x'), ba_predict_full))),
                      }
    time_.weight += time() - start_time_w
    if maxworkers == 1:
        if use_tqdm:
            iterator = enumerate(tqdm(data_df_split, total=no_of_chunks, desc='Sequential weights',
                                      leave=False, dynamic_ncols=True,
                                      )
                                 )
        else:
            iterator = enumerate(data_df_split)
        with ExitStack() as stack:
            session = stack.enter_context(IateCudaSession(devices)) if devices else None
            weight_executor = None
            if (devices and no_of_chunks > 1 and weight_gen_cfg.mp_parallel > 1
                    and int_cfg.mp_backend == 'joblib' and not int_cfg.mp_use_old_ray
                    and int_cfg.mp_weights_type != 2):
                weight_executor = stack.enter_context(
                    StreamedWeightExecutor(int_cfg, weight_gen_cfg.mp_parallel))
            for chunk_idx, data_df_chunk in iterator:
                (_, time_chunk, weights_dic_data_chunk, pot_iate_chunk, pot_iate_var_chunk,
                 txt_iate_chunk, w_ate_chunk, w_bala_chunk, w_gate_chunk,
                 ) = get_weights_aggregateweights_iate_chunk(
                    data_df_chunk, chunk_idx=chunk_idx, cuda_session=session,
                    weight_gen_cfg=weight_gen_cfg, weight_executor=weight_executor,
                    tv_feature_spec=tv_feature_spec, **kw_get_weights)
                (time_, w_ate, w_bala, w_gate, pot_iate, pot_iate_var
                 ) = update_weights_iates(time_=time_,
                                          w_ate=w_ate, w_bala=w_bala, w_gate=w_gate,
                                          pot_iate=pot_iate, pot_iate_var=pot_iate_var,
                                          time_chunk=time_chunk,
                                          w_ate_chunk=w_ate_chunk, w_bala_chunk=w_bala_chunk,
                                          w_gate_chunk=w_gate_chunk,
                                          pot_iate_chunk=pot_iate_chunk,
                                          pot_iate_var_chunk=pot_iate_var_chunk,
                                          indices=indices_split[chunk_idx], n_rows=n_rows
                                          )
                progress_clean_memory(output=output_clean, current_idx=chunk_idx + 1,
                                      total=no_of_chunks, clean_mem=False
                                      )
                if chunk_idx == 0:
                    weights_dic_data = weights_dic_data_chunk
                    txt_iate = txt_iate_chunk

    elif int_cfg.mp_use_old_ray:
        print_object_store(gen_cfg, int_cfg.mem_object_store_3)
        kw_get_weights_ref = ray.put(kw_get_weights)

        still_running = [ray_get_weights_aggregateweights_iate_chunk.remote(data_df_chunk,
                                                                            chunk_idx=chunk_idx,
                                                                            kw=kw_get_weights_ref,
                                                                            )
                         for chunk_idx, data_df_chunk in enumerate(data_df_split)
                         ]
        jdx = 0
        pbar = (tqdm(total=no_of_chunks, desc='Sequential weights', leave=False, dynamic_ncols=True,
                     )
                if use_tqdm else None
                )
        try:
            while len(still_running) > 0:
                finished, still_running = ray.wait(still_running, num_returns=1)
                finished_res = ray.get(finished)
                for result in finished_res:
                    (chunk_idx, time_chunk, weights_dic_data_chunk,
                     pot_iate_chunk, pot_iate_var_chunk, txt_iate_chunk,
                     w_ate_chunk, w_bala_chunk, w_gate_chunk,
                     ) = result

                    (time_, w_ate, w_bala, w_gate, pot_iate, pot_iate_var
                     ) = update_weights_iates(time_=time_,
                                              w_ate=w_ate, w_bala=w_bala, w_gate=w_gate,
                                              pot_iate=pot_iate, pot_iate_var=pot_iate_var,
                                              time_chunk=time_chunk,
                                              w_ate_chunk=w_ate_chunk,
                                              w_bala_chunk=w_bala_chunk,
                                              w_gate_chunk=w_gate_chunk,
                                              pot_iate_chunk=pot_iate_chunk,
                                              pot_iate_var_chunk=pot_iate_var_chunk,
                                              indices=indices_split[chunk_idx],
                                              n_rows=n_rows,
                                              add_chunk_time=False,
                                              )

                    if chunk_idx == 0:
                        weights_dic_data = weights_dic_data_chunk
                        txt_iate = txt_iate_chunk

                    jdx += 1
                    if pbar is not None:
                        pbar.update(1)

                    progress_clean_memory(output=output_clean, current_idx=jdx, total=no_of_chunks,
                                          clean_mem=False
                                          )
        finally:
            if pbar is not None:
                pbar.close()

        (kw_get_weights_ref, finished_res, finished,    # pylint: disable=unbalanced-tuple-unpacking
         ) = ray_del_refs(kw_get_weights_ref,
                          f1=finished_res, f2=finished, mp_ray_del=int_cfg.mp_ray_del,
                          )
    else:
        start_time_w = time()
        try:
            ray_err_txt = 'Ray does not start up in sequential weight estimation.'
            executor = make_forest_executor(int_cfg=int_cfg, maxworkers=maxworkers,
                                            ray_err_txt=ray_err_txt,
                                            )
        except (RuntimeError, ImportError) as exc:
            if int_cfg.mp_backend in ('ray', 'joblib'):
                maxworkers = 1
                executor = SequentialExecutor()
            else:
                failtext = 'Failed to make executor in sequential weight estimation.'
                raise RuntimeError(failtext) from exc
        time_.weight += time() - start_time_w
        try:
            start_time_w = time()
            data_handle = executor.put_shared(kw_get_weights, name='sequential_weight_data')
            tasks = [TaskSpec(func=backend_get_weights_aggregateweights_iate_chunk,
                              args=(data_df_chunk,),
                              kwargs={'chunk_idx': chunk_idx, 'data': data_handle},
                              name=f'sequential_weight_chunk_{chunk_idx}',
                              )
                     for chunk_idx, data_df_chunk in enumerate(data_df_split)
                     ]
            (time_, w_ate, w_bala, w_gate, pot_iate, pot_iate_var,
             weights_dic_data, txt_iate,
             ) = sequential_weights_parallel(executor=executor, tasks=tasks,
                                             int_cfg=int_cfg, gen_cfg=gen_cfg,
                                             maxworkers=maxworkers, no_of_chunks=no_of_chunks,
                                             time_=time_,
                                             w_ate=w_ate, w_bala=w_bala, w_gate=w_gate,
                                             pot_iate=pot_iate, pot_iate_var=pot_iate_var,
                                             indices_split=indices_split, n_rows=n_rows,
                                             weights_dic_data=weights_dic_data,
                                             txt_iate=txt_iate,
                                             )
            if maxworkers > 1:
                time_.weight += time() - start_time_w   # time_ not updated inside function
        finally:
            executor.shutdown()

    if ba_predict_full is not None:
        # Chunk workers return only training data; aggregate targets use the full sample.
        weights_dic_data['ba_feature_map'] = forest_dic.get('ba_feature_map')
        weights_dic_data['ba_prediction_data'] = data_df
        weights_dic_data['ba_predict'] = ba_predict_full
        weights_dic_data['ba_predict_sources'] = (mcf_.p_ba_cfg.use_x,
                                                  mcf_.p_ba_cfg.use_prog_score,
                                                  mcf_.p_ba_cfg.use_prop_score)
    if gen_cfg.with_output and gen_cfg.verbose and int_cfg.memory_print:
        print_mememory_statistics(gen_cfg, 'Sequential weighting and IATE estimation: End')

    # 3) Compute IATEs (effects)
    if p_cfg.iate and (round_ == 'regular' or eff_flags.iate_eff):
        effect.iate_dic[idx_round], dtime = aggregate_pots(mcf_,
                                                           pot_iate, pot_iate_var,
                                                           effect_dic=effect.iate_dic[idx_round],
                                                           txt=txt_iate, fold=fold, title='IATE',
                                                           )
        del pot_iate, pot_iate_var   # Remove fromn memory
        time_.iate += dtime

    # 4) Compute aggregate effects
    if he.need_ate_weights(round_, eff_flags, p_cfg.gate or p_cfg.bgate or p_cfg.cbgate):
        # Estimate ATE n fold
        (w_ate, pot_ate, pot_ate_var, txt_ate, dtime,
         ) = ate_estimate_pot(mcf_,
                              data_df=data_df,
                              w_ate=w_ate, weights_dic=weights_dic_data,
                              balancing_test=False, w_ate_only=False, with_output=True,
                              iv=gen_cfg.iv, pred_alloc=False,
                              tv_scores_pred_precomp=tv_scores_pred_full,
                              )
        time_.ate += dtime
        # Aggregate ATEs over folds
        effect.ate_dic[idx_round], dtime = aggregate_pots(mcf_,
                                                          pot_ate, pot_ate_var,
                                                          effect_dic=effect.ate_dic[idx_round],
                                                          txt=txt_ate, fold=fold, title='ATE',
                                                          )
        time_.ate += dtime

        # Compute balancing tests
        if p_cfg.bt_yes:
            (_, pot_bala, pot_bala_var, txt_bala, dtime,
             ) = ate_estimate_pot(mcf_,
                                  data_df=data_df,
                                  w_ate=w_bala, weights_dic=weights_dic_data,
                                  balancing_test=True, w_ate_only=False, with_output=True,
                                  iv=gen_cfg.iv, pred_alloc=False,
                                  tv_scores_pred_precomp=tv_scores_pred_full,
                                  )
            time_.bala += dtime
            # Aggregate Balancing results over folds
            effect.bala_dic[idx_round], dtime = aggregate_pots(mcf_,
                                                               pot_bala, pot_bala_var,
                                                               effect_dic
                                                                   =effect.bala_dic[idx_round],
                                                               txt=txt_bala, fold=fold,
                                                               title='Balancing check',
                                                               )
            time_.bala += dtime

    # Compute GATEs
    if p_cfg.gate and (round_ == 'regular' or eff_flags.gate_eff):
        (pot_gate, pot_gate_var, pot_gate_mate, pot_gate_mate_var, effect.gate_est_dic, txt_gate,
         dtime) = gate_estimate_pot(mcf_,
                                    data_df=data_df,
                                    w_gate_all=w_gate, w_atemain=w_ate,
                                    weights_dic_data=weights_dic_data,
                                    gate_type='GATE', paras_cbgate=None, z_name_cbgate=None,
                                    gate_context=gate_context,
                                    tv_scores_pred_precomp=tv_scores_pred_full,
                                    with_output=True, iv=gen_cfg.iv,
                                    )
        time_.gate += dtime
        effect.gate_dic[idx_round], dtime = aggregate_pots(mcf_,
                                                           pot_gate, pot_gate_var,
                                                           effect_dic=effect.gate_dic[idx_round],
                                                           txt=txt_gate, fold=fold,
                                                           pot_is_list=True, title='GATE',
                                                           )
        time_.gate += dtime
        if pot_gate_mate is not None:
            (effect.gate_m_ate_dic[idx_round], dtime,
             ) = aggregate_pots(mcf_,
                                pot_gate_mate, pot_gate_mate_var,
                                effect_dic=effect.gate_m_ate_dic[idx_round], txt=txt_gate,
                                fold=fold,
                                pot_is_list=True, title='GATE minus ATE',
                                )
            time_.gate += dtime

    time_bgate_start = time()
    if p_cfg.bgate and (round_ == 'regular' or eff_flags.gate_eff):
        (y_pot_bgate_f, y_pot_var_bgate_f, y_pot_mate_bgate_f, y_pot_mate_var_bgate_f,
         effect.bgate_est_dic, txt_w_f, effect.txt_b
         ) = bgate_est_low_memory(mcf_,
                                  data_df=data_df, forest_dic=forest_dic, gate_type='BGATE',
                                  )
        effect.bgate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                        y_pot_bgate_f, y_pot_var_bgate_f,
                                                        effect_dic=effect.bgate_dic[idx_round],
                                                        txt=txt_w_f, fold=fold,
                                                        pot_is_list=True, title='BGATE',
                                                        )
        if y_pot_mate_bgate_f is not None:
            (effect.bgate_m_ate_dic[idx_round], _,
             ) = aggregate_pots(mcf_,
                                y_pot_mate_bgate_f, y_pot_mate_var_bgate_f,
                                effect_dic=effect.bgate_m_ate_dic[idx_round],
                                txt=txt_w_f, fold=fold, pot_is_list=True, title='BGATE minus ATE',
                                )
    time_.bgate += time() - time_bgate_start

    # CBGATE
    time_cbg_start = time()
    if p_cfg.cbgate and (round_ == 'regular' or eff_flags.gate_eff):
        (y_pot_cbgate_f, y_pot_var_cbgate_f, y_pot_mate_cbgate_f, y_pot_mate_var_cbgate_f,
         effect.cbgate_est_dic, txt_w_f, effect.txt_am,
         ) = bgate_est_low_memory(mcf_,
                                  data_df=data_df, forest_dic=forest_dic, gate_type='CBGATE',
                                  )
        effect.cbgate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                         y_pot_cbgate_f, y_pot_var_cbgate_f,
                                                         effect_dic =effect.cbgate_dic[idx_round],
                                                         txt=txt_w_f, fold=fold,
                                                         pot_is_list=True, title='CBGATE',
                                                         )
        if y_pot_mate_cbgate_f is not None:
            (effect.cbgate_m_ate_dic[idx_round], _
             ) = aggregate_pots(mcf_,
                                y_pot_mate_cbgate_f, y_pot_mate_var_cbgate_f,
                                effect_dic=effect.cbgate_m_ate_dic[idx_round], txt=txt_w_f,
                                fold=fold, pot_is_list=True, title='CBGATE minus ATE',
                                )
    time_.cbgate += time() - time_cbg_start
    if int_cfg.del_forest:
        del forest_dic['forest']


def effect_with_full_weights(mcf_: 'ModifiedCausalForest', *,
                             data_df: DataFrame,
                             forest_dic: dict,
                             eff_flags: 'EffParaFlags',
                             effect: 'EffectDicts',
                             time_: he.TimeState,
                             round_: str,
                             idx_round: int,
                             fold: int,
                             tv_scores_dc: 'TvScores | None',
                             ) -> None:    # Dataclasses (effect, time) will be updated
    """Compute the effects by first computing weights and then effects with full weight matrix."""
    if tv_scores_dc is not None and tv_scores_dc.scores_df is not None:
        data_df = concat((data_df.reset_index(drop=True),
                          tv_scores_dc.scores_df.reset_index(drop=True),
                          ),
                         axis=1,
                         )
    weights_dic, delta_time = get_weights_mp(data_df, forest_dic,
                                             reg_round=round_ == 'regular',
                                             cf_cfg=mcf_.cf_cfg, ct_cfg=mcf_.ct_cfg,
                                             gen_cfg=mcf_.gen_cfg, int_cfg=mcf_.int_cfg,
                                             p_cfg=mcf_.p_cfg, var_cfg=mcf_.var_cfg,
                                             gen_tv_cfg_yes=mcf_.gen_tv_cfg.yes,
                                             )
    time_.weight += delta_time

    time_a_start = time()
    if round_ == 'regular' or eff_flags.ate_eff:
        # Estimate ATE n fold
        w_ate, y_pot_f, y_pot_var_f, txt_w_f = ate_est(mcf_, data_df, weights_dic)

        # Aggregate ATEs over folds
        effect.ate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                      y_pot_f, y_pot_var_f,
                                                      effect_dic=effect.ate_dic[idx_round],
                                                      txt=txt_w_f, fold=fold, title='ATE',
                                                      )
    else:
        w_ate = None
    time_.ate += time() - time_a_start

    # Compute balancing tests
    time_b_start = time()
    if round_ == 'regular' or eff_flags.ate_eff:
        if mcf_.p_cfg.bt_yes:
            _, y_pot_f, y_pot_var_f, txt_w_f = ate_est(mcf_,
                                                       data_df, weights_dic,
                                                       balancing_test=True,
                                                       )
            # Aggregate Balancing results over folds
            effect.bala_dic[idx_round], _ = aggregate_pots(mcf_,
                                                           y_pot_f, y_pot_var_f,
                                                           effect_dic=effect.bala_dic[idx_round],
                                                           txt=txt_w_f, fold=fold,
                                                           title='Balancing check: ',
                                                           )
    time_.bala += time() - time_b_start

    # BGATE
    time_bgate_start = time()
    if mcf_.p_cfg.bgate and (round_ == 'regular' or eff_flags.gate_eff):
        (y_pot_bgate_f, y_pot_var_bgate_f, y_pot_mate_bgate_f, y_pot_mate_var_bgate_f,
         effect.bgate_est_dic, txt_w_f, effect.txt_b) = bgate_est(mcf_,
                                                                  data_df, forest_dic,
                                                                  gate_type='BGATE'
                                                                  )
        effect.bgate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                        y_pot_bgate_f, y_pot_var_bgate_f,
                                                        effect_dic=effect.bgate_dic[idx_round],
                                                        txt=txt_w_f, fold=fold, pot_is_list=True,
                                                        title='BGATE',
                                                        )
        if y_pot_mate_bgate_f is not None:
            (effect.bgate_m_ate_dic[idx_round], _
             ) = aggregate_pots(mcf_,
                                y_pot_mate_bgate_f, y_pot_mate_var_bgate_f,
                                effect_dic=effect.bgate_m_ate_dic[idx_round], txt=txt_w_f,fold=fold,
                                pot_is_list=True, title='BGATE minus ATE',
                                )
    time_.bgate += time() - time_bgate_start

    # CBGATE
    time_cbg_start = time()
    if mcf_.p_cfg.cbgate and (round_ == 'regular' or eff_flags.gate_eff):
        (y_pot_cbgate_f, y_pot_var_cbgate_f, y_pot_mate_cbgate_f, y_pot_mate_var_cbgate_f,
         effect.cbgate_est_dic, txt_w_f, effect.txt_am,) = bgate_est(mcf_,
                                                                     data_df, forest_dic,
                                                                     gate_type='CBGATE'
                                                                     )
        effect.cbgate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                         y_pot_cbgate_f, y_pot_var_cbgate_f,
                                                         effect_dic=effect.cbgate_dic[idx_round],
                                                         txt=txt_w_f, fold=fold, pot_is_list=True,
                                                         title='CBGATE',
                                                         )
        if y_pot_mate_cbgate_f is not None:
            (effect.cbgate_m_ate_dic[idx_round], _
             ) = aggregate_pots(mcf_,
                                y_pot_mate_cbgate_f, y_pot_mate_var_cbgate_f,
                                effect_dic=effect.cbgate_m_ate_dic[idx_round],
                                txt=txt_w_f, fold=fold, pot_is_list=True, title='CBGATE minus ATE',
                                )
    time_.cbgate += time() - time_cbg_start
    if mcf_.int_cfg.del_forest:
        del forest_dic['forest']
    # IATE
    time_i_start = time()
    if mcf_.p_cfg.iate and (round_ == 'regular' or eff_flags.iate_eff):
        if mcf_.gen_tv_cfg.yes:
            x_tv_df = data_df[mcf_.var_cfg.x_name_tv]
        else:
            x_tv_df = None
        (y_pot_f, y_pot_var_f, y_pot_m_ate_f, y_pot_m_ate_var_f, txt_w_f
         ) = iate_est_mp(mcf_,
                         weights_dic,
                         w_ate=w_ate, reg_round=round_ == 'regular',
                         x_tv_df=x_tv_df, weight_diagnostics=mcf_.p_cfg.iate_m_ate,
                         )
        effect.iate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                       y_pot_f, y_pot_var_f,
                                                       effect_dic=effect.iate_dic[idx_round],
                                                       txt=txt_w_f, fold=fold, title='IATE',
                                                       )
        if y_pot_m_ate_f is not None:
            effect.iate_m_ate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                                 y_pot_m_ate_f, y_pot_m_ate_var_f,
                                                                 effect_dic=effect.iate_m_ate_dic[
                                                                     idx_round],
                                                                 txt=txt_w_f, fold=fold,
                                                                 title='IATE minus ATE',
                                                                 )
    time_.iate += time() - time_i_start

    # QIATE
    time_q_start = time()
    if mcf_.p_cfg.qiate and mcf_.p_cfg.iate and (round_ == 'regular' or eff_flags.qiate_eff):
        pot_y_order, pot_y_var_order = y_pot_f, y_pot_var_f
        need_order = round_ != 'regular' and not eff_flags.iate_eff
        need_order_se = mcf_.p_cfg.qiate_bias_adjust and pot_y_var_order is None
        if need_order or need_order_se:
            # Compute ranking moments separately from the reported IATE aggregation.
            mcf_order = copy(mcf_)
            mcf_order.p_cfg = copy(mcf_.p_cfg)
            mcf_order.p_cfg.iate_se = mcf_.p_cfg.qiate_bias_adjust
            mcf_order.p_cfg.iate_m_ate = False
            (pot_y_order, pot_y_var_order, _, _, _
             ) = iate_est_mp(mcf_order, weights_dic, w_ate=None, reg_round=True,
                             weight_diagnostics=False)

        (y_pot_qiate_f, y_pot_var_qiate_f,
         y_pot_mmed_qiate_f, y_pot_mmed_var_qiate_f, y_pot_mopp_qiate_f,
         y_pot_mopp_var_qiate_f, effect.qiate_est_dic, txt_w_f
         ) = qiate_est(mcf_, data_df, weights_dic, pot_y_order, y_pot_var=pot_y_var_order)
        effect.qiate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                        y_pot_qiate_f, y_pot_var_qiate_f,
                                                        effect_dic=effect.qiate_dic[idx_round],
                                                        txt=txt_w_f, fold=fold, pot_is_list=True,
                                                        title='QIATE',
                                                        )
        if y_pot_mmed_qiate_f is not None:
            effect.qiate_m_med_dic[idx_round], _ = aggregate_pots(mcf_,
                                                                  y_pot_mmed_qiate_f,
                                                                  y_pot_mmed_var_qiate_f,
                                                                  effect_dic=effect.qiate_m_med_dic[
                                                                     idx_round],
                                                                  txt=txt_w_f, fold=fold,
                                                                  pot_is_list=True,
                                                                  title='QIATE minus QIATE(median))'
                                                                  )
        if y_pot_mopp_qiate_f is not None:
            effect.qiate_m_opp_dic[idx_round], _ = aggregate_pots(mcf_,
                                                                  y_pot_mopp_qiate_f,
                                                                  y_pot_mopp_var_qiate_f,
                                                                  effect_dic=effect.qiate_m_opp_dic[
                                                                   idx_round],
                                                                  txt=txt_w_f,  fold=fold,
                                                                  pot_is_list=True,
                                                                  title='QIATE(q) minus QIATE(1-q))'
                                                                  )
    time_.qiate += time() - time_q_start  # QIATE

    # GATE
    time_g_start = time()
    if mcf_.p_cfg.gate and (round_ == 'regular' or eff_flags.gate_eff):
        (y_pot_gate_f, y_pot_var_gate_f, y_pot_mate_gate_f, y_pot_mate_var_gate_f,
         effect.gate_est_dic, txt_w_f) = gate_est(mcf_, data_df, weights_dic, w_ate)

        effect.gate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                       y_pot_gate_f, y_pot_var_gate_f,
                                                       effect_dic=effect.gate_dic[idx_round],
                                                       txt=txt_w_f, fold=fold, pot_is_list=True,
                                                       title='GATE',
                                                       )
        if y_pot_mate_gate_f is not None:
            effect.gate_m_ate_dic[idx_round], _ = aggregate_pots(mcf_,
                                                                 y_pot_mate_gate_f,
                                                                 y_pot_mate_var_gate_f,
                                                                 effect_dic=effect.gate_m_ate_dic[
                                                                     idx_round],
                                                                 txt=txt_w_f, fold=fold,
                                                                 pot_is_list=True,
                                                                 title='GATE minus ATE',
                                                                 )
    time_.gate += time() - time_g_start


def get_weights_aggregateweights_iate_chunk(data_df_chunk: DataFrame, *,
                                            forest_dic: dict,
                                            round_: str,
                                            mcf_seq: 'ModifiedCausalForest',
                                            eff_flags: 'EffParaFlags',
                                            chunk_idx: int,
                                            gate_context: he.GateContext | None = None,
                                            indices_split: list[NDArray[Any]] | None = None,
                                            x_tv_pred_full_df: DataFrame | None = None,
                                            tv_score_names: list[str] | None = None,
                                            tv_scores_pred_full:
                                                list[NDArray[Any] | None] | None = None,
                                            ba_predict_full: dict[str, ArrayLike] | None = None,
                                            cuda_session: IateCudaSession | None = None,
                                            weight_gen_cfg: 'GenCfg | None' = None,
                                            weight_executor: StreamedWeightExecutor | None = None,
                                            tv_feature_spec: 'TvFeatureSpec | None' = None,
                                            ) -> tuple[int,
                                                       he.TimeState,
                                                       dict,
                                                       NDArray[Any],
                                                       ArrayLike,
                                                       str,
                                                       ArrayLike,
                                                       ArrayLike,
                                                       list[ArrayLike] | None,
                                                       ]:
    """Compute IATEs for this chunk of data and accumulate weights for aggregate effects."""
    time_chunk = he.TimeState()     # Initialise timing
    # Get IATE weights for the chunk of the prediction data
    if weight_gen_cfg is None:
        weight_gen_cfg = mcf_seq.gen_cfg
    elif mcf_seq.int_cfg.mp_weights_type != 2 and weight_gen_cfg.mp_parallel > len(data_df_chunk):
        # Row-parallel weight builders need at most one CPU worker per target.
        weight_gen_cfg = copy(weight_gen_cfg)
        weight_gen_cfg.mp_parallel = len(data_df_chunk)
    weights_dic, dtime = get_weights_mp(data_df_chunk, forest_dic,
                                        reg_round=round_ == 'regular',
                                        cf_cfg=mcf_seq.cf_cfg, ct_cfg=mcf_seq.ct_cfg,
                                        gen_cfg=weight_gen_cfg, int_cfg=mcf_seq.int_cfg,
                                        p_cfg=mcf_seq.p_cfg, var_cfg=mcf_seq.var_cfg,
                                        gen_tv_cfg_yes=mcf_seq.gen_tv_cfg.yes,
                                        print_progress=False, weight_executor=weight_executor,
                                        )
    time_chunk.weight += dtime

    if ba_predict_full is not None:
        if indices_split is None:
            raise ValueError('Bias-adjustment feature reuse requires chunk row positions.')
        score_rows = indices_split[chunk_idx]
        if len(score_rows) != len(data_df_chunk):
            raise ValueError('Bias-adjustment feature positions do not match chunk rows.')
        weights_dic['ba_predict'] = tuple(None if block is None else block[score_rows, :]
                                          for block in (ba_predict_full['prog'],
                                                        ba_predict_full['prop'],
                                                        ba_predict_full['x']))
        weights_dic['ba_predict_sources'] = (mcf_seq.p_ba_cfg.use_x,
                                             mcf_seq.p_ba_cfg.use_prog_score,
                                             mcf_seq.p_ba_cfg.use_prop_score)

    # The following parameters will not be computed because they need access to the full
    # weight matrix:
    # IATE - ATE, QIATEs (needs individual weights at least for inference, but most likely in the
    #                     implementation also for the point estimator)

    # 1) Compute IATE (potential outcomes)
    # IATE
    if mcf_seq.p_cfg.iate and (round_ == 'regular' or eff_flags.iate_eff):
        if tv_feature_spec is not None:
            x_tv_pred_chunk = transform_x_tv(data_df_chunk, tv_feature_spec)
        elif x_tv_pred_full_df is not None and indices_split is not None:
            if tv_score_names is None:
                tv_score_names = []
            tv_spec = fit_tv_feature_spec(weights_dic['x_tv_df'],
                                          mcf_seq.var_cfg,
                                          zero_tol=mcf_seq.int_cfg.zero_tol,
                                          score_names=tv_score_names,
                                          )
            x_tv_pred_chunk = transform_x_tv(x_tv_pred_full_df.iloc[indices_split[chunk_idx]],
                                             tv_spec,
                                             )
        else:
            x_tv_pred_chunk = None

        tv_scores_pred_chunk = None
        if tv_scores_pred_full is not None:
            if indices_split is None:
                raise ValueError('Prediction score reuse requires chunk row positions.')
            score_rows = indices_split[chunk_idx]
            if len(score_rows) != len(data_df_chunk):
                raise ValueError('Prediction score positions do not match chunk rows.')
            tv_scores_pred_chunk = [None if scores is None else scores[score_rows, :]
                                    for scores in tv_scores_pred_full]

        pot_iate, pot_iate_var, txt_iate, dtime = iate_pot_est(mcf_seq,
                                                               data_df=data_df_chunk,
                                                               weights_dic=weights_dic,
                                                               round_=round_,
                                                               x_tv_pred_np=x_tv_pred_chunk,
                                                               print_progress=False,
                                                               cuda_session=cuda_session,
                                                               tv_scores_pred_precomp
                                                                   =tv_scores_pred_chunk,
                                                               )
        time_chunk.iate += dtime
    else:
        pot_iate, pot_iate_var, txt_iate = None, None, ''

    # Accumulate weights for ATE and balancing test
    gate_like_yes = mcf_seq.p_cfg.gate or mcf_seq.p_cfg.bgate or mcf_seq.p_cfg.cbgate
    if he.need_ate_weights(round_, eff_flags, gate_like_yes):
        w_ate, dtime = ate_weights(mcf_seq,
                                   data_df=data_df_chunk, weights_dic=weights_dic,
                                   balancing_test=False, w_ate_only=False,
                                   with_output=chunk_idx==0, iv=mcf_seq.gen_cfg.iv,
                                   pred_alloc=False,
                                   )
        time_chunk.ate += dtime

        if mcf_seq.p_cfg.bt_yes:
            w_bala, dtime = ate_weights(mcf_seq,
                                        data_df=data_df_chunk, weights_dic=weights_dic,
                                        balancing_test=True, w_ate_only=False,
                                        with_output=chunk_idx==0, iv=mcf_seq.gen_cfg.iv,
                                        pred_alloc=False,
                                        )
            time_chunk.bala += dtime
        else:
            w_bala = None
    else:
        w_ate = w_bala = None

    # Accumulate weights for GATE estimation
    if mcf_seq.p_cfg.gate and (round_ == 'regular' or eff_flags.gate_eff):
        w_gate, dtime = gate_weights(mcf_seq,
                                     data_df=data_df_chunk, weights_dic=weights_dic,
                                     gate_context=gate_context,
                                     with_output=chunk_idx==0, iv=mcf_seq.gen_cfg.iv,
                                    )
        time_chunk.gate += dtime
    else:
        w_gate = None

    if chunk_idx == 0:
        del weights_dic['weights']   # Other information in weights_dic is independent of chuncks
        for key in ('ba_feature_map', 'ba_prediction_data', 'ba_predict', 'ba_predict_sources'):
            weights_dic.pop(key, None)
        weights_dic_data = weights_dic
    else:
        weights_dic_data = weights_dic = None

    return (chunk_idx, time_chunk, weights_dic_data, pot_iate, pot_iate_var, txt_iate,
            w_ate, w_bala, w_gate,
            )


def backend_get_weights_aggregateweights_iate_chunk(data_df_chunk: DataFrame, *,
                                                    chunk_idx: int,
                                                    data: dict[str, Any],
                                                    ) -> tuple[int, he.TimeState, dict,
                                                               NDArray[Any], ArrayLike, str,
                                                               ArrayLike, ArrayLike,
                                                               list[ArrayLike] | None,
                                                               ]:
    """Backend wrapper using a direct shared-data argument."""
    return get_weights_aggregateweights_iate_chunk(data_df_chunk, **data, chunk_idx=chunk_idx)


# The following is used for the case when an ray import fails
def ray_get_weights_aggregateweights_iate_chunk_plain(data_df_chunk: DataFrame, *,
                                                      chunk_idx: int,
                                                      kw: dict[str, Any],
                                                      ) -> tuple[int, he.TimeState, dict,
                                                                 NDArray[Any], ArrayLike, str,
                                                                 ArrayLike, ArrayLike,
                                                                 list[ArrayLike] | None,
                                                                 ]:
    """Ray wrapper unpacking shared keyword dictionary."""
    return get_weights_aggregateweights_iate_chunk(data_df_chunk,
                                                   **kw,
                                                   chunk_idx=chunk_idx,
                                                   )

if ray is not None:
    ray_get_weights_aggregateweights_iate_chunk = ray.remote(
        ray_get_weights_aggregateweights_iate_chunk_plain
        )
else:
    ray_get_weights_aggregateweights_iate_chunk = None   # # pylint: disable=C0103


def sequential_weights_parallel(*, executor: Any,
                                tasks: list[TaskSpec],
                                maxworkers: int,
                                int_cfg: Any,
                                gen_cfg: Any,
                                no_of_chunks: int,
                                time_: he.TimeState,
                                w_ate: ArrayLike,
                                w_bala: ArrayLike,
                                w_gate: ArrayLike,
                                pot_iate: ArrayLike,
                                pot_iate_var: mcf_vi.Variance,
                                indices_split: list[NDArray[Any]],
                                n_rows: int,
                                weights_dic_data: dict | None,
                                txt_iate: str | None,
                                ) -> tuple[he.TimeState, ArrayLike, ArrayLike, ArrayLike, 
                          ArrayLike, mcf_vi.Variance, dict | None, str | None]:
    """Run chunk tasks with backend-agnostic progress-bar support."""
    use_tqdm, output_clean = tqdm_setup(tqdm, gen_cfg.with_output and gen_cfg.verbose)

    pbar = (tqdm(total=no_of_chunks, desc='Sequential weights', leave=False, dynamic_ncols=True,)
            if use_tqdm else None
            )
    jdx = 0
    try:
        for result in map_task_batches(executor=executor, tasks=tasks,
                                       int_cfg=int_cfg, maxworkers=maxworkers,
                                       min_worker_waves=1,
                                       stream_results=True,
                                       ):
            (chunk_idx, time_chunk, weights_dic_data_chunk, pot_iate_chunk, pot_iate_var_chunk,
             txt_iate_chunk, w_ate_chunk, w_bala_chunk, w_gate_chunk,
             ) = result

            (time_, w_ate, w_bala, w_gate, pot_iate, pot_iate_var
             ) = update_weights_iates(time_=time_,
                                      w_ate=w_ate, w_bala=w_bala, w_gate=w_gate,
                                      pot_iate=pot_iate, pot_iate_var=pot_iate_var,
                                      time_chunk=time_chunk,
                                      w_ate_chunk=w_ate_chunk, w_bala_chunk=w_bala_chunk,
                                      w_gate_chunk=w_gate_chunk,
                                      pot_iate_chunk=pot_iate_chunk,
                                      pot_iate_var_chunk=pot_iate_var_chunk,
                                      indices=indices_split[chunk_idx], n_rows=n_rows,
                                      add_chunk_time=False,
                                      )
            if chunk_idx == 0:
                weights_dic_data = weights_dic_data_chunk
                txt_iate = txt_iate_chunk

            jdx += 1
            if pbar is not None:
                pbar.update(1)

            progress_clean_memory(output=output_clean, current_idx=jdx, total=no_of_chunks,
                                  clean_mem=False,
                                  )
    finally:
        if pbar is not None:
            pbar.close()

    return time_, w_ate, w_bala, w_gate, pot_iate, pot_iate_var, weights_dic_data, txt_iate


def iate_pot_est(mcf_: 'ModifiedCausalForest', *,
                 data_df: DataFrame,
                 weights_dic: dict[str, Any],
                 round_: str,
                 x_tv_pred_np: NDArray[Any] | None = None,
                 print_progress: bool = True,
                 cuda_session: IateCudaSession | None = None,
                 tv_scores_pred_precomp: list[NDArray[Any] | None] | None = None,
                 ) -> tuple[NDArray, ArrayLike, str, float]:
    """Compute potential outcomes for IATE."""
    time_start = time()
    if mcf_.gen_tv_cfg.yes:
        x_tv_df = data_df[mcf_.var_cfg.x_name_tv]
    else:
        x_tv_df = None

    pot_chunk, pot_var_chunk, _, _, txt_w = iate_est_mp(mcf_,
                                                        weights_dic,
                                                        w_ate=None, reg_round=round_ == 'regular',
                                                        x_tv_df=x_tv_df, x_tv_pred_np=x_tv_pred_np,
                                                        print_progress=print_progress,
                                                        cuda_session=cuda_session,
                                                        tv_scores_pred_precomp
                                                            =tv_scores_pred_precomp,
                                                        )
    return pot_chunk, pot_var_chunk, txt_w, time() - time_start


def combine_iate(pot_iate: ArrayLike,
                 pot_iate_var: mcf_vi.Variance, *,
                 pot_chunk: ArrayLike,
                 pot_var_chunk: mcf_vi.Variance,
                 indices: NDArray,
                 rows_total: int,
                 ) -> tuple[ArrayLike, mcf_vi.Variance, float]:
    """Stack IATEs."""
    if pot_chunk is None:
        return None, None, 0

    time_start = time()
    if pot_iate is None:
        pot_iate = np.empty((rows_total, pot_chunk.shape[1], pot_chunk.shape[2]),
                            dtype=pot_chunk.dtype,
                            )
        if pot_var_chunk is not None:
            pot_iate_var = mcf_vi.empty_like(pot_var_chunk, pot_iate.shape)

    pot_iate[indices, :] = pot_chunk
    if pot_var_chunk is not None:
        mcf_vi.assign(pot_iate_var, indices, pot_var_chunk)

    return pot_iate, pot_iate_var, time() - time_start


def get_maxworkers(*, gen_cfg: 'GenCfg', zero_tol: float) -> int:
    """Get number of maxworkers."""
    if gen_cfg.mp_parallel < 1.5:
        return 1

    return (find_no_of_workers(gen_cfg.mp_parallel, gen_cfg.sys_share, zero_tol=zero_tol)
            if gen_cfg.mp_automatic else gen_cfg.mp_parallel
            )


def update_weights_iates(*,
                         time_: he.TimeState,
                         w_ate: ArrayLike,
                         w_bala: ArrayLike,
                         w_gate: ArrayLike,
                         pot_iate: ArrayLike,
                         pot_iate_var: mcf_vi.Variance,
                         time_chunk: he.TimeState,
                         w_ate_chunk: ArrayLike,
                         w_bala_chunk: ArrayLike,
                         w_gate_chunk: list[ArrayLike] | None,
                         pot_iate_chunk: ArrayLike,
                         pot_iate_var_chunk:  ArrayLike,
                         indices: NDArray,
                         n_rows: int,
                         add_chunk_time: bool = True,
                         ) -> tuple[he.TimeState, ArrayLike, ArrayLike, ArrayLike, ArrayLike, 
                          mcf_vi.Variance]:
    """Update weights and IATEs with results from next chunk."""
    if add_chunk_time:
        he.add_dataclass_attributes_inplace(time_, time_chunk)  # Update time

    if w_ate_chunk is not None:
        w_ate, dtime = he.accumulate_weights(w_ate, w_ate_chunk)
        time_.ate += dtime

    if w_bala_chunk is not None:
        w_bala, dtime = he.accumulate_weights(w_bala, w_bala_chunk)
        time_.bala += dtime

    if w_gate_chunk is not None:
        if w_gate is None:
            w_gate = [None] * len(w_gate_chunk)
        for jdx, gate_j in enumerate(w_gate_chunk):
            w_gate[jdx], dtime = he.accumulate_weights(w_gate[jdx], gate_j)
            time_.gate += dtime

    if pot_iate_chunk is not None:
        pot_iate, pot_iate_var, dtime = combine_iate(pot_iate, pot_iate_var,
                                                     pot_chunk=pot_iate_chunk,
                                                     pot_var_chunk=pot_iate_var_chunk,
                                                     indices=indices,
                                                     rows_total=n_rows,
                                                     )
        time_.iate += dtime

    return time_, w_ate, w_bala, w_gate, pot_iate, pot_iate_var


def make_mcf_seq_for_low_memory(mcf_: 'ModifiedCausalForest') -> Any:
    """Copy worker settings while sharing fitted version-score models and caches.

    Score containers and metadata remain private to this worker configuration.
    Shared fitted models, scalers, and cached scores must be used read-only.
    """
    score_memo: dict[int, Any] = {}
    score_rounds = list(mcf_.gen_tv_cfg.scores_version_list or [])
    score_rounds.append(mcf_.gen_tv_cfg.scores_version_round)

    for scores_by_main in score_rounds:
        if scores_by_main is None:
            continue
        for score_dc in scores_by_main:
            shared_objects = [score_dc.scores_df, score_dc.scores_np]
            if score_dc.instances is not None:
                shared_objects.extend(score_dc.instances)
            if score_dc.scalers is not None:
                shared_objects.extend(score_dc.scalers)
            for obj in shared_objects:
                if obj is not None:
                    score_memo[id(obj)] = obj

    mcf_seq = SimpleNamespace(gen_cfg=deepcopy(mcf_.gen_cfg),
                              int_cfg=deepcopy(mcf_.int_cfg),
                              p_cfg=deepcopy(mcf_.p_cfg),
                              var_cfg=deepcopy(mcf_.var_cfg),
                              ct_cfg=deepcopy(mcf_.ct_cfg),
                              cf_cfg=deepcopy(mcf_.cf_cfg),
                              p_ba_cfg=deepcopy(mcf_.p_ba_cfg),
                              gen_tv_cfg=deepcopy(mcf_.gen_tv_cfg, memo=score_memo),
                              var_x_values=deepcopy(mcf_.var_x_values),
                              low_mem_cfg=deepcopy(mcf_.low_mem_cfg),
                              )
    mcf_seq.gen_cfg.mp_parallel = 1
    mcf_seq.gen_cfg.with_output = False

    return mcf_seq
