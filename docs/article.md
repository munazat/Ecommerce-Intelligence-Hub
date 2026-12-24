# The churn model was the easy part

*How a retention analytics system for an online retailer turned a churn score into a contact
list that makes money, and why the most useful results were the ones that did not flatter
the model.*

## The question behind the question

A UK online wholesaler of gifts and homewares sells to about 5,900 customers. A small share of
them pays the bills: 1,353 customers, 23% of the base, generate 80% of revenue. Each quarter
the growth team has a retention budget and three questions. Who is about to stop buying? What
are they worth? And whom should we actually contact?

Most churn projects answer the first question and stop. A score is not a decision, though.
Contacting someone costs money, a voucher is wasted on customers who would have bought anyway,
and saving a £40-a-quarter account is not worth a £3 contact. The interesting work starts
where the classifier ends.

The data is the public Online Retail II dataset: a million order lines from December 2009 to
December 2011. Everything below is reproducible from the repository.

## Freezing the clock

Churn here is not an event. Nobody cancels a subscription; customers just stop ordering. So
churn was defined as *no order in the next 90 days*, a window chosen from the data rather
than assumed: the share of customers who lapse is 62% at 30 days, 43% at 90 and 37% at 180,
and the curve flattens after 90.

The first engineering decision was the most important one. A model trained on a table of
"current" customer features leaks the future, because those features were computed with
knowledge of the period the label describes. Instead, the warehouse builds a snapshot per
customer per month. Each row sees only orders strictly before its date, and its label only the
90 days after. A test inserts a purchase after a snapshot date and checks that the features do
not move. It then checks that they *do* move once the purchase is genuinely in the past, so
the test cannot pass by accident.

The split is temporal too. The model trains on 14 monthly snapshots and is tested on four
later months. Training snapshots whose 90-day label window would overlap the test months are
dropped, because otherwise the last months of training would quietly see the answers.

## The model that did not win

The gradient-boosted model (LightGBM, tuned with Optuna on purged rolling folds) was compared
with three alternatives on the four held-out months:

| Model | PR-AUC |
|---|---|
| "Longest since last order" rule | 0.469 |
| Logistic regression | 0.636 |
| BG/NBD, a 2005 probabilistic model | 0.639 |
| LightGBM | 0.639 |

A paired bootstrap puts the difference between LightGBM and BG/NBD at 0.001, with a 95%
interval from −0.012 to 0.013. It is a tie. The churn signal in this business lives almost
entirely in recency and frequency, and a well-fitted probabilistic model captures it.

LightGBM still ships, for reasons unrelated to accuracy. It explains every individual score
("142 days since the last order, 4.2 times this customer's usual gap, raises churn risk"),
it uses information BG/NBD cannot (returns, product breadth, time of year), and it transfers
to a new store without refitting. The tie is written in the README, not buried, and so is the
fact that logistic regression is slightly ahead in every one of the four test months.

Calibration told a similar story. Platt scaling and isotonic regression, the textbook fixes,
both made the probabilities worse on the held-out months. The training period had a higher
churn rate than the test period, and the calibrators faithfully learned the wrong level. The
raw model was closer, so it ships raw.

## Where the money is

With a churn probability and an expected spend for every customer, the value of contacting
one of them is:

> expected profit = P(churn) x save rate x spend x (margin − voucher)
> − P(no churn) x redemption rate x spend x voucher − contact cost

The second term is the one most plans leave out: loyal customers redeem vouchers they did not
need. Under a 40% margin, a 10% voucher, a £3 contact, and save rates of 15% for active and 5%
for lapsed customers:

| Rule | Contacts | Expected profit |
|---|---|---|
| Contact everyone | 5,853 | −£31,277 |
| Churn probability above 0.5 | 4,242 | £2,615 |
| Expected profit above zero | 1,907 | £7,092 |

With a fixed budget the optimiser ranks customers by profit per pound of cash spent. £5,000
buys 377 contacts and an expected £3,642.

## The save rate nobody knows

Every number in that table rests on assumed save rates, and no observational data can
identify them. Contacting a customer and seeing them buy does not prove the contact caused the
purchase. So the brief never shows a single profit figure: it shows the profit at 5%, 10% and
15%, and the rate at which the list breaks even. Here the full list pays only if more than
9.8% of at-risk active customers and 3.1% of lapsed ones come back. At 5% for everyone it
loses £3,000.

Every plan also ships with a power calculation. A 377-customer list with a one-in-five holdout
can only detect an uplift of 16.8% or more, against a planned effect of 8.9%. The £5,000
campaign cannot measure itself; the first test has to run on the full profitable list, which
detects 7.2%, or pool several campaigns.

A simulation makes the point sharper. With a known, synthetic treatment effect laid over the
real customers, targeting the riskiest 30% captured *less* true uplift than random targeting
(9.1 against 29.4 units), because the customers most likely to leave were also the least
persuadable. An uplift model captured 41.3. It is labelled as a simulation everywhere it
appears, and it is the argument for running the experiment.

## Next quarter, and a baseline that wins

The forecast had its own baseline problem. Four models were backtested on nine rolling
origins against "same week last year". The Christmas closure, when weekly revenue falls to
about a fifth of normal, broke every log-scale model until those weeks were interpolated
before fitting and the closure was put back afterwards.

A harmonic regression had the best weekly shape, 9% lower MASE than the seasonal baseline. But
its settings were tuned on the same folds that scored it, its 80% interval contained 94% of
outcomes (too wide, not admirably safe), and for the number a business actually plans to, the
quarter total, "same weeks last year" was closer: 6.7% mean absolute error against 11.8%.
The forecast page shows the weekly shape; nobody should pay for its quarter total.

## What an outside review found

Before showing this to anyone, I asked for a hostile review: clone it, run it, try to break
it. It broke in ways 254 passing tests had not.

The Customer 360 page opened on a "£40k" customer and recommended a contact. Their real spend
was £649.50: they had placed a £38,970 order and cancelled it three minutes later, and the
value model, trained on gross orders, read the cancelled order as loyalty. Values are now
scaled by the share of orders each customer kept, and anyone who kept nothing is never worth
a contact.

The churn model had only learned from customers who bought in the last 90 days, yet it scored
customers silent for a year, and put them at 63% churn when 93% of such customers never came
back. BG/NBD, which reads each customer's own rhythm, put them at 91%. It now scores them.

The upload path had been tested on clean data. A file laid out the way Shopify really exports
orders, with the email and status only on each order's first line and an order `Total` that
includes shipping, lost most of its rows without a warning. Prices written "Rs. 1,778" crashed
the page. The reader now handles Shopify's real layout, refunds, text prices, day-first dates
and phone-only customers, and the owner confirms the totals before seeing any result.

Most important, the review ran a second real retailer through the upload path. The value
model, trained on a UK wholesaler's pounds, overstated that shop's next-quarter revenue up to
3.8 times. The store's own refitted BG/NBD and Gamma-Gamma models, already in the code but not
used for the headline, landed within 0.77-1.11x. That benchmark is now in the repository.

## Turning it into a product

A model in a notebook helps nobody, so the same scoring bundle sits behind four surfaces:

- a **dashboard** with a Customer 360 view, a campaign optimiser with sliders for every
  assumption, and a forecast page with its backtest;
- a **two-page PDF brief** whose every sentence is a template filled from a computed
  number, so the prose can only be wrong if the arithmetic is;
- a **REST API** that scores any customer from features or raw order lines;
- an **upload page** that takes a Shopify or WooCommerce export, shows what it read for the
  owner to confirm, refits the value models on that store's history and returns the brief.

The same features are computed in SQL for training and in Python for serving, and a test
checks they agree to the penny on every customer.

## What I would tell another team

1. **Beat a simple rule before you celebrate.** The recency rule is the bar, not zero.
2. **Publish the tie.** A model that matches a 2005 baseline is fine. Hiding it is not.
3. **Price the decision, not the prediction.** Vouchers given to loyal customers are the cost
   that turns "contact everyone at risk" into a loss.
4. **Size the experiment before the campaign.** A test too small to answer the question is a
   cost with no information.
5. **Make every number traceable.** If a sentence in a board pack cannot be regenerated from
   code, it will drift.
6. **Read one customer's orders.** Hundreds of tests passed; opening the top customer's five
   invoices found the worst bug.
7. **Show it a shop it was not trained on.** A model tested on one business has only learned
   that business.

The code, the briefs and the dashboard are in the
[repository](https://github.com/munazat/Ecommerce-Intelligence-Hub).
