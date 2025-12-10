##########################################1
## Fit Prophet Model to see how it does ##2
##########################################3

library(prophet)

## Choose Store and Dept5
store <- 17 # I did 176
dept <- 17 # I used 177
  
## Filter and Rename to match prophet syntax9
sd_train <- train_full %>%
  filter(Store==store, Dept==dept) %>%
  rename(y=Weekly_Sales, ds=Date)
sd_test <- test_full %>%
  filter(Store==store, Dept==dept) %>%
  rename(ds=Date)

## Fit a prophet model17
prophet_model <- prophet() %>%
  add_regressor("CPI") %>%
  add_regressor("Unemployment") %>%
  add_regressor("total_markdown") %>%
  fit.prophet(df=sd_train)

fitted_vals <- predict(prophet_model, df=sd_train) #For Plotting Fitted Values2
test_preds <- predict(prophet_model, df=sd_test) #Predictions are called "yhat"3

## Plot Fitted and Forecast on Same Plot5
ggplot() +
  geom_line(data = sd_train, mapping = aes(x = ds, y = y, color = "Data")) +
  geom_line(data = fitted_vals, mapping = aes(x = as.Date(ds), y = yhat, color = "Fitted")) +
  geom_line(data = test_preds, mapping = aes(x = as.Date(ds), y = yhat, color = "Forecast")) +
  scale_color_manual(values = c("Data" = "black", "Fitted" = "blue", "Forecast" = "red")) +
  labs(color="")