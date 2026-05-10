# How To Run

## 1. Put data in `data/raw`

Use these file names:

- `data/raw/creditcard.csv`
- `data/raw/train_transaction.csv`

## 2. Run the synthetic demo

```bash
python run_experiment.py --dataset synthetic
```

## 3. Run the Credit Card Fraud dataset

```bash
python run_experiment.py --dataset creditcard
```

Generate plots at the same time:

```bash
python run_experiment.py --dataset creditcard --plot
```

## 4. Run the IEEE-CIS dataset

```bash
python run_experiment.py --dataset ieee
```

## 5. Check results

The output file is:

- `results/summary.csv`
- `results/plots/`
