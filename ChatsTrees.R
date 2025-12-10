## ===========================
## Libraries
## ===========================
library(tidyverse)
library(vroom)
library(tidymodels)
library(DataExplorer)
library(lightgbm)
library(future)
library(doFuture)
library(foreach)
library(parallel)
library(bonsai)
library(finetune)
library(lubridate)

## ===========================
## Read Data
## ===========================
train <- vroom("./train.csv")
test <- vroom("./test.csv")
features <- vroom("./features.csv")
stores <- vroom("./stores.csv")  # store metadata

#########
## EDA ##
#########
# plot_missing(features)
# plot_missing(test)

## ===========================
## Feature Engineering: Markdowns
## ===========================
features <- features %>%
  mutate(across(starts_with("MarkDown"), ~ replace_na(., 0))) %>%
  mutate(across(starts_with("MarkDown"), ~ pmax(., 0))) %>%
  mutate(
    MarkDown_Total = rowSums(across(starts_with("MarkDown")), na.rm = TRUE),
    MarkDown_Flag  = if_else(MarkDown_Total > 0, 1, 0),
    MarkDown_Log   = log1p(MarkDown_Total)
  ) %>%
  select(-MarkDown1, -MarkDown2, -MarkDown3, -MarkDown4, -MarkDown5)

## ===========================
## Impute CPI / Unemployment
## ===========================
feature_recipe <- recipe(~ ., data = features) %>%
  step_mutate(DecDate = decimal_date(Date)) %>%
  step_impute_bag(
    CPI, Unemployment,
    impute_with = imp_vars(DecDate, Store)
  )

imputed_features <- prep(feature_recipe) %>% juice()

## ===========================
## Add Store Metadata
## ===========================
features2 <- imputed_features %>%
  left_join(stores, by = "Store")

## ===========================
## Merge Train / Test
## ===========================
fullTrain <- left_join(train, features2, by = c("Store", "Date")) %>%
  select(-IsHoliday.y) %>%
  rename(IsHoliday = IsHoliday.x) %>%
  select(-MarkDown_Total)  # we keep MarkDown_Flag and MarkDown_Log

fullTest <- left_join(test, features2, by = c("Store", "Date")) %>%
  select(-IsHoliday.y) %>%
  rename(IsHoliday = IsHoliday.x) %>%
  select(-MarkDown_Total)

# Optional
# plot_missing(fullTrain)
# plot_missing(fullTest)

## ===========================
## Fallback Statistics (Item 3)
## ===========================
# Global mean by department
global_dept_means <- fullTrain %>%
  group_by(Dept) %>%
  summarise(global_dept_mean = mean(Weekly_Sales), .groups = "drop")

# Mean by Store-Dept (for shrinkage)
store_dept_means <- fullTrain %>%
  group_by(Store, Dept) %>%
  summarise(store_dept_mean = mean(Weekly_Sales), .groups = "drop")

# Count of training rows per Store-Dept
train_counts <- fullTrain %>%
  count(Store, Dept, name = "n_train")

# Overall mean fallback
overall_mean <- mean(fullTrain$Weekly_Sales, na.rm = TRUE)

# Threshold for using the model vs. shrinkage
min_rows_model <- 15L

## ===========================
## Global LightGBM Model (Item 4)
## ===========================

set.seed(123)

# IMPORTANT: Make all predictors numeric for LightGBM
global_rec <- recipe(Weekly_Sales ~ ., data = fullTrain) %>%
  # make IsHoliday numeric and Type a factor
  step_mutate(
    IsHoliday = as.integer(IsHoliday),
    Type      = factor(Type)
  ) %>%
  # create date-based features
  step_date(Date, features = c("week", "month", "year")) %>%
  # drop raw Date
  step_rm(Date) %>%
  # dummy encode any nominal predictors (e.g., Type)
  step_dummy(all_nominal_predictors()) %>%
  # numeric imputation & remove zero-variance
  step_impute_mean(all_numeric_predictors()) %>%
  step_zv(all_predictors())

# LightGBM via bonsai
boost_model <- boost_tree(
  trees          = tune(),
  tree_depth     = tune(),
  learn_rate     = tune(),
  loss_reduction = tune(),
  min_n          = tune()
) %>%
  set_engine("lightgbm") %>%
  set_mode("regression")

global_wf <- workflow() %>%
  add_recipe(global_rec) %>%
  add_model(boost_model)

# Cross-validation setup
folds <- vfold_cv(fullTrain, v = 5)

# Hyperparameter grid
grid <- grid_latin_hypercube(
  trees(),
  tree_depth(),
  learn_rate(),
  loss_reduction(),
  min_n(),
  size = 20  # adjust for more/less thorough tuning
)

ctrl <- control_race(
  verbose       = TRUE,
  save_pred     = FALSE,
  save_workflow = FALSE
)

tuned <- tune_race_anova(
  global_wf,
  resamples = folds,
  grid      = grid,
  metrics   = metric_set(rmse),
  control   = ctrl
)

best_params <- select_best(tuned)

final_wf <- finalize_workflow(global_wf, best_params) %>%
  fit(fullTrain)

## ===========================
## Predict on Test
## ===========================
test_pred_tbl <- predict(final_wf, new_data = fullTest)

## ===========================
## Apply Fallback Logic
## ===========================
test_with_preds <- fullTest %>%
  # join counts & means
  left_join(train_counts,      by = c("Store", "Dept")) %>%
  left_join(global_dept_means, by = "Dept") %>%
  left_join(store_dept_means,  by = c("Store", "Dept")) %>%
  # replace NAs / missing stats
  mutate(
    n_train          = replace_na(n_train, 0L),
    global_dept_mean = if_else(is.na(global_dept_mean), overall_mean, global_dept_mean),
    store_dept_mean  = if_else(is.na(store_dept_mean),  global_dept_mean, store_dept_mean)
  ) %>%
  bind_cols(test_pred_tbl)  # adds .pred

# Use:
# - no training rows -> global_dept_mean
# - 1..(min_rows_model-1) rows -> shrink store_dept_mean toward global_dept_mean
# - >= min_rows_model rows -> model prediction
test_with_preds <- test_with_preds %>%
  mutate(
    Weekly_Sales = case_when(
      n_train == 0 ~ global_dept_mean,
      n_train > 0 & n_train < min_rows_model ~
        ((n_train * store_dept_mean) +
           (min_rows_model - n_train) * global_dept_mean) / min_rows_model,
      TRUE ~ .pred
    )
  )

## ===========================
## Build Submission & Write
## ===========================
submission <- test_with_preds %>%
  transmute(
    Id           = paste(Store, Dept, Date, sep = "_"),
    Weekly_Sales = Weekly_Sales
  )

vroom_write(
  x    = submission,
  file = "./Predictions.csv",
  delim = ","
)
