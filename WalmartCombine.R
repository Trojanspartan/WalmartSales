features_rec <- recipe(~., data = features) %>%
  step_mutate(DecDate = as.numeric(Date)) %>%
  step_mutate(IsHoliday_feat = IsHoliday) %>% 
  step_impute_bag(CPI, Unemployment,
                  impute_with = imp_vars(DecDate, Store))

features_clean = juice(prep(features_rec))

stores_clean <- stores

train_full <- train %>%
  left_join(features_clean, by = c("Store", "Date")) %>%
  left_join(stores_clean, by = "Store")

test_full <- test %>%
  left_join(features_clean, by = c("Store", "Date")) %>%
  left_join(stores_clean, by = "Store")

train_full <- train_full %>% select(-IsHoliday_feat)
test_full  <- test_full  %>% select(-IsHoliday_feat)

train_full <- train_full %>%
  mutate(
    across(starts_with("MarkDown"),
           ~ if_else(is.na(.), 1, 0),
           .names = "{.col}_was_na")
  ) %>%
  mutate(
    across(starts_with("MarkDown") & !ends_with("was_na"),
           ~ if_else(is.na(.), 0, .))
  )

test_full <- test_full %>%
  mutate(
    across(starts_with("MarkDown"),
           ~ if_else(is.na(.), 1, 0),
           .names = "{.col}_was_na")
  ) %>%
  mutate(
    across(starts_with("MarkDown") & !ends_with("was_na"),
           ~ if_else(is.na(.), 0, .))
  )

train_full <- train_full %>%
  mutate(
    total_markdown = MarkDown1 + MarkDown2 + MarkDown3 + MarkDown4 + MarkDown5,
    has_markdown   = if_else(total_markdown > 0, 1, 0)
  )

test_full <- test_full %>%
  mutate(
    total_markdown = MarkDown1 + MarkDown2 + MarkDown3 + MarkDown4 + MarkDown5,
    has_markdown   = if_else(total_markdown > 0, 1, 0)
  )
