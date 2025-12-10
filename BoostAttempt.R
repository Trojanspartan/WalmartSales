Sys.setenv(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1",
           OPENBLAS_NUM_THREADS = "1", NUMEXPR_NUM_THREADS = "1")

plan(multisession, workers = max(1, parallel::detectCores() - 1))
registerDoFuture()
options(future.scheduling = 2)

rec_boost <- recipe(Weekly_Sales ~ ., data = train_full) %>%
  step_mutate(DecDate = as.numeric(Date)) %>%
  step_date(Date, features=c("dow", "doy")) %>%
  step_range(Date_doy, min=0, max=pi) %>%
  step_mutate(sinDOY=sin(Date_doy), cosDOY=cos(Date_doy)) %>%
  step_rm(Date) %>%
  step_impute_bag(CPI, Unemployment,
                  impute_with = imp_vars(DecDate, Store)) %>%
  step_mutate(IsHoliday = as.numeric(IsHoliday)) 
  # step_mutate(Weekly_Sales = log(Weekly_Sales)) %>%
  # step_lag(Weekly_Sales, lag=1) %>%
  # step_window(Weekly_Sales, size = 3, statistic = "mean")

boost_model <- boost_tree(tree_depth=tune(),
                          trees=tune(),
                          learn_rate=tune()) %>%
  set_engine("lightgbm") %>%
  set_mode("regression")

boost_wf <- workflow() %>%
  add_recipe(rec_boost) %>%
  add_model(boost_model)

mygrid <- grid_regular(
  trees(),
  tree_depth(),
  learn_rate(),
  levels = 5
)

folds <- vfold_cv(train_full, v = 5, repeats = 1)

rf_metrics <- metric_set(rmse, rsq, mae)

rf_tuned <- tune_grid(
  boost_wf,
  resamples = folds,
  grid      = mygrid,
  metrics   = rf_metrics,
  control = control_grid(verbose = TRUE, parallel_over = "resamples")
)

best_params <- select_best(rf_tuned, metric = "rmse")

final_rf_wf <- finalize_workflow(boost_wf, best_params)

final_rf_fit <- fit(final_rf_wf, data = train_full)

pred_df <- predict(final_rf_fit, new_data = test_full) %>%
  rename(.pred_log = .pred) %>%
  mutate(count = pmax(0, exp(.pred_log)))

plan(sequential)
registerDoSEQ()