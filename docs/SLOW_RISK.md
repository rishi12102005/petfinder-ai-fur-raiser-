# 100-day risk: rules fixed before training

Written December 30, 2026, before the models in this section were trained. An exploratory screen on the same
development listings came first, so any result here is a development result and not independent confirmation.

**Question.** Will the listing still be waiting after 100 days (`AdoptionSpeed == 4`)? It is a second answer next to
the 30-day risk. The two scores must never be compared with each other.

**Baseline.** The dedicated 100-day profile model (notebook, "A second target"), recalibrated out of fold.

**Gate for each photo term.** On the 12,760 development listings with rescuer-grouped folds:

1. the lower end of the 95% interval for the AUC gain, from resampling rescuers, is above zero;
2. the Brier score is no worse than the baseline.

Listings without a photo keep the baseline score. A term that fails is not exported.

**Product rule.** The 100-day risk is information only. It never changes the goal, the food budget or the sponsor order.

**Rescuer history.** The data has no dates, so past listings are simulated: listings that share rescuer, species, age
and state arrive as one batch, batches arrive in random order, and only earlier batches count. An outcome of 100 days
or more is known 35% of the time and a faster one 65% of the time. The result is reported and not shipped. A stress
test lets 30% of rescuers claim at least five slow past listings.
