# British Airways Customer Bookings Prediction

This project predicts whether a British Airways customer will complete a flight booking, and measures which booking details affect that prediction most. All the work is in one Jupyter notebook, bookings.ipynb.

## Data

data/customer_booking.csv has 50,000 bookings. 7,478 of them (15%) were completed. Each row describes one booking:

- num_passengers: number of passengers
- sales_channel: where the booking was made (Internet or Mobile)
- trip_type: round trip, one way, or circle trip
- purchase_lead: days between booking and travel
- length_of_stay: days spent at the destination
- flight_hour and flight_day: departure hour and day of the week
- route: origin and destination airports, for example AKLDEL
- booking_origin: country the booking was made from
- wants_extra_baggage, wants_preferred_seat and wants_in_flight_meals: whether the customer added each extra
- flight_duration: flight length in hours
- booking_complete: whether the booking was completed (the target)

## Method

The notebook log-transforms purchase_lead and length_of_stay to reduce skew, and splits route into separate origin and destination airports. Numeric columns are scaled with RobustScaler, and categorical columns are one-hot encoded.

30% of the bookings are held out as a test set, stratified by outcome. The notebook tunes 4 classifiers with a grid search and 3-fold cross-validation. They're logistic regression, a linear classifier trained with stochastic gradient descent (SGDClassifier), random forest, and Bernoulli naive Bayes. Scaling and encoding are refitted inside each fold, so the validation fold never informs the preprocessing.

Because only 15% of bookings are completed, each model weights its errors on completed bookings more heavily. The linear models and random forest use class_weight="balanced", and naive Bayes uses equal class priors.

The grid search picks parameters by F1 score on completed bookings. Accuracy is a poor guide with this imbalance, since a model that predicts no booking is ever completed is 85% accurate.

## Results

Scores on the 15,000 test bookings:

| Model                 | F1    | Recall | Precision | ROC AUC |
| --------------------- | ----- | ------ | --------- | ------- |
| Random forest         | 0.434 | 0.707  | 0.313     | 0.783   |
| SGD linear classifier | 0.430 | 0.750  | 0.301     | 0.773   |
| Logistic regression   | 0.429 | 0.743  | 0.301     | 0.776   |
| Bernoulli naive Bayes | 0.400 | 0.754  | 0.272     | 0.750   |

Random forest has the highest F1 and ROC AUC. The 2 linear models are within 0.005 F1 of it and find slightly more of the completed bookings (74% to 75%, compared with 71%). Precision is low for every model. Only about 3 in 10 bookings flagged as completed actually are.

Permutation importance on the SGD linear classifier puts booking_origin well ahead of every other feature. Shuffling it lowers F1 by 0.118. The origin and destination airports come next (0.042 and 0.041), then sales_channel (0.008). No other feature lowers F1 by more than 0.007.

The notebook also compares class weights with 2 resampling methods. SMOTE-ENN scored about the same as class weights and took 6 times as long to run. SMOTE-NC followed by ENN scored lower for every model.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```sh
uv sync
uv run jupyter notebook bookings.ipynb
```

uv installs Python 3.10 and the locked dependencies.
