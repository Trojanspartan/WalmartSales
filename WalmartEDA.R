library(dplyr)
library(tidyverse)
library(lubridate)

train = vroom::vroom("train.csv")
test = vroom::vroom("test.csv")
features = vroom::vroom("features.csv")
sample = vroom::vroom("sampleSubmission.csv")
stores = vroom::vroom("stores.csv")

train <- train %>% mutate(Date = ymd(Date))
test  <- test  %>% mutate(Date = ymd(Date))
features <- features %>% mutate(Date = ymd(Date))

train %>% 
  summarize(
    n = n(),
    n_negative = sum(Weekly_Sales < 0),
    min = min(Weekly_Sales),
    max = max(Weekly_Sales)
  )

train %>% 
  ggplot(aes(x = Weekly_Sales)) +
  geom_histogram(bins = 100) +
  scale_x_continuous(limits = c(-5000, 100000)) +   # clip extreme outliers for visualization
  labs(title = "Distribution of Weekly_Sales (clipped)")

features %>% 
  summarize(across(everything(), ~ mean(is.na(.)))) %>% 
  pivot_longer(everything(), names_to = "variable", values_to = "na_prop") %>%
  arrange(desc(na_prop))
