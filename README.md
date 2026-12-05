# LSRF

**Lead-Stacked Residual Fusion** for multimodal hydrological forecasting. Code for the manuscript *Interpretable Multimodal Hydrological Forecasting via Lead-Stacked Residual Fusion*.

LSRF forecasts daily precipitation, mean temperature, and wind speed on basin grids. Each term reads one modality, learns from that modality's own record, and fits the error the previous term left. The terms add up to the forecast, so the contribution of each modality is exact.

| Step | Term | Reads | Model | Script |
|---|---|---|---|---|
| A | Climatology | Gauge analysis | Calendar-day mean, ±15-day smoothing | `scripts/build_climatology.py` |
| B | Observation | Recent fields, large-scale context | Ridge regression | `scripts/build_teleconnection_prior.py` |
| C | Reanalysis | ERA5 | CNN with out-of-fold hand-off, leads 1–7 | `scripts/build_era5_cnn_prior.py` |
| D | Forecast model | GEFS reforecast, terrain | Cell-shared decoder, leads 1–15 | `scripts/build_gefs_cell_expert.py` |

## Run one grid

```bash
pip install -r requirements.txt
CACHE=data/regions/<grid>
GEFS=<path-to-gefs-reforecast>

python -I scripts/build_climatology.py --cache_dir $CACHE --train_ratio 0.7 --persist_means 30,90,180,400 --out clim_norm_ms.npz
python -I scripts/build_teleconnection_prior.py --cache_dir $CACHE --clim_file clim_norm_ms.npz --ctx national,era5 --short_leads 1,2,3,5,7 --out clim_norm_tele3.npz
python -I scripts/zero_prior_leads.py --cache_dir $CACHE --clim_file clim_norm_tele3.npz --var 0 --from_lead 15 --out clim_norm_tele3_p14.npz
python scripts/build_era5_cnn_prior.py --cache_dir $CACHE --clim_file clim_norm_tele3.npz --width 64 --dropout 0.3 --days 1 --seeds 0,1,2,3,4,5,6,7,8,9 --out era5cnn_tele3.npz
python -I scripts/build_gefs_expert.py --cache_dir $CACHE --fit_ratio 0.7 --gefs_dir $GEFS --era5_table era5cnn_tele3.npz --out gefs_mos_full.npz
python -I scripts/build_gefs_cell_expert.py --cache_dir $CACHE --fit_ratio 0.7 --gefs_dir $GEFS --era5_table era5cnn_tele3.npz --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1 --seeds 0,1,2 --out simple_terrain.npz
python -I scripts/score_dense_val.py --cache_dir $CACHE --era5_table era5cnn_tele3.npz --tables simple_terrain.npz --ref simple_terrain.npz --out dense_val.json
```

Each grid cache needs `X_dyn.dat`, `mask.npy`, the context fields, and `terrain_stats.npy`. They come from `scripts/build_region_cache.py`, `build_national_context.py`, `build_era5_context.py`, `crop_era5_boxes.py`, and `build_terrain_features.py`. GEFS fields come from `make_gefs_dates.py` and `download_gefs_r2.py`.

Files named `r15/v68*.txt` hold the commands as run, one job per line in the form `<job> [@options] <command>`. In them, `code/` is this repository on the training server, and absolute paths refer to that server.

The 167-cell Danjiangkou grid merges two reanalysis tables by lead with `scripts/merge_era5_cnn_tables.py --split 3`.

## Experiments

| Manuscript part | Code | Commands |
|---|---|---|
| Comparison methods | `scripts/pp_stat_baselines.py`, `unet_baselines.py`, `fusion_baselines.py` | |
| Training order, joint training | `r15/joint_fusion.py`, `r15/order_score.py` | `r15/v68d_ea1.txt` |
| Out-of-fold hand-off | `r15/check_tables.py` | `r15/v68b_ea2.txt` |
| Attribution | `scripts/interp_decompose.py`, `interp_era5_saliency.py`, `r15/posthoc_vs_exact.py` | `r15/v68f_ea3.txt` |
| Streamflow | `scripts/build_flow_stations.py`, `flow_lstm.py` | |
| Review experiments (validation only) | `r15/make_rev1.py`, `scripts/rev1_flood_events.py`, `paper/tgrs/tables_src/make_supplement.py` | `r15/rev1_queue.txt` |
| Figures, tables | `paper/tgrs/figs_src/`, `paper/tgrs/tables_src/` | |

## Not included

Data, trained weights, and result files are not in this repository, so the figure and table scripts need those results to run. The inputs are CN05.1, ERA5 (WeatherBench 2), GEFS Reforecast v2, Copernicus GLO-90, HydroSHEDS and HydroBASINS, and daily streamflow records. Set `HYDRO_RAW` to the raw-data folder for the two `prep_system_*` scripts.
