## Libraries I need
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

## Read in the Data
train    <- vroom("./train.csv")
test     <- vroom("./test.csv")
features <- vroom("./features.csv")
stores   <- vroom("./stores.csv")  # <--- NEW

#########
## EDA ##
#########
# plot_missing(features)
# plot_missing(test)

### Impute Missing Markdowns
features <- features %>%
  mutate(across(starts_with("MarkDown"), ~ replace_na(., 0))) %>%
  mutate(across(starts_with("MarkDown"), ~ pmax(., 0))) %>%
  mutate(
    MarkDown_Total = rowSums(across(starts_with("MarkDown")), na.rm = TRUE),
    MarkDown_Flag  = if_else(MarkDown_Total > 0, 1, 0),
    MarkDown_Log   = log1p(MarkDown_Total)
  ) %>%
  select(-MarkDown1, -MarkDown2, -MarkDown3, -MarkDown4, -MarkDown5)

## Impute Missing CPI and Unemployment
feature_recipe <- recipe(~., data = features) %>%
  step_mutate(DecDate = decimal_date(Date)) %>%
  step_impute_bag(
    CPI, Unemployment,
    impute_with = imp_vars(DecDate, Store)
  )

imputed_features <- juice(prep(feature_recipe))

## Add store metadata (Type, Size) to features  ---- (Item 1)
features2 <- imputed_features %>%
  left_join(stores, by = "Store")

########################
## Merge the Datasets ##
########################

fullTrain <- left_join(train, features2, by = c("Store", "Date")) %>%
  select(-IsHoliday.y) %>%
  rename(IsHoliday = IsHoliday.x) %>%
  select(-MarkDown_Total)

fullTest <- left_join(test, features2, by = c("Store", "Date")) %>%
  select(-IsHoliday.y) %>%
  rename(IsHoliday = IsHoliday.x) %>%
  select(-MarkDown_Total)

plot_missing(fullTrain)
plot_missing(fullTest)

###########################################
## Precompute Fallback Means (Item 3)    ##
###########################################

# Global mean by department
global_dept_means <- fullTrain %>%
  group_by(Dept) %>%
  summarise(global_dept_mean = mean(Weekly_Sales), .groups = "drop")

# Overall mean as last-resort fallback
overall_mean <- mean(fullTrain$Weekly_Sales, na.rm = TRUE)

# Minimum rows required before fitting a model
min_rows_model <- 15L

##################################
## Loop Through the Store-depts ## 
## and generate predictions.    ##
##################################

all_preds <- tibble(Id = character(), Weekly_Sales = numeric())
n_storeDepts <- fullTest %>% distinct(Store, Dept) %>% nrow()
cntr <- 0

for (store in unique(fullTest$Store)) {
  
  store_train <- fullTrain %>%
    filter(Store == store)
  store_test <- fullTest %>%
    filter(Store == store)
  
  for (dept in unique(store_test$Dept)) {
    
    ## Filter Test and Training Data
    dept_train <- store_train %>%
      filter(Dept == dept)
    dept_test <- store_test %>%
      filter(Dept == dept)
    
    n_train <- nrow(dept_train)
    
    ## If Statements for data scenarios (Improved fallbacks)
    if (n_train == 0) {
      
      ## No training data for this store-dept: use global dept mean, then overall mean
      dept_global_mean <- global_dept_means %>%
        filter(Dept == dept) %>%
        pull(global_dept_mean)
      
      if (length(dept_global_mean) == 0 || is.na(dept_global_mean)) {
        dept_global_mean <- overall_mean
      }
      
      preds <- dept_test %>%
        transmute(
          Id           = paste(Store, Dept, Date, sep = "_"),
          Weekly_Sales = dept_global_mean
        )
      
    } else if (n_train < min_rows_model) {
      
      ## Small sample: shrink dept mean toward global dept mean (Item 3)
      dept_mean <- mean(dept_train$Weekly_Sales)
      
      dept_global_mean <- global_dept_means %>%
        filter(Dept == dept) %>%
        pull(global_dept_mean)
      
      if (length(dept_global_mean) == 0 || is.na(dept_global_mean)) {
        dept_global_mean <- overall_mean
      }
      
      # Shrinkage weight based on sample size
      w <- n_train / min_rows_model
      shrink_mean <- w * dept_mean + (1 - w) * dept_global_mean
      
      preds <- dept_test %>%
        transmute(
          Id           = paste(Store, Dept, Date, sep = "_"),
          Weekly_Sales = shrink_mean
        )
      
    } else {
      
      ## Fit a random forest model (now using store metadata via Type/Size)
      my_recipe <- recipe(Weekly_Sales ~ ., data = dept_train) %>%
        step_mutate(
          Holiday = as.integer(IsHoliday),
          Type    = factor(Type)     # ensure Type is treated as categorical
        ) %>%
        step_date(Date, features = c("month", "year")) %>%
        step_rm(Date, Store, Dept, IsHoliday)
      
      my_model <- rand_forest(
        mtry  = 5,
        trees = 500,
        min_n = 5
      ) %>%
        set_engine("ranger") %>%
        set_mode("regression")
      
      my_wf <- workflow() %>%
        add_recipe(my_recipe) %>%
        add_model(my_model) %>%
        fit(dept_train)
      
      preds <- dept_test %>%
        transmute(
          Id = paste(Store, Dept, Date, sep = "_"),
          Weekly_Sales = predict(my_wf, new_data = .) %>%
            pull(.pred)
        )
      
    }
    
    ## Bind predictions together
    all_preds <- bind_rows(all_preds, preds)
    
    ## Print out Progress
    cntr <- cntr + 1
    cat("Store", store, "Department", dept, "Completed.",
        round(100 * cntr / n_storeDepts, 1), "% overall complete.\n")
    
  } ## End Dept Loop
  
} ## End Store Loop

## Write out predictions
vroom_write(
  x    = all_preds,
  file = "./Predictions.csv",
  delim = ","
)
