# Filter Comparison Study: Testing Claims About Adaptive Price Filtering

## Motivation

I came across an article making compelling claims about Kalman filters for stock price prediction:

> "What if your price filter could adjust itself automatically, responding faster when markets truly change and ignoring randomness when they do not?"

The article argued that Kalman filters "consistently outperform traditional moving averages" and provide "institutional-grade insight" for traders. As someone interested in separating signal from noise in time series, I wanted to test these claims empirically.

More importantly, I wondered: **If adaptive filtering is so powerful, can modern deep learning approaches (LSTM, Transformers) do even better?**

## What I Did

I designed a controlled comparison study with five filtering approaches:

### Traditional Filters
- **Simple Moving Average (SMA-30)**: 30-day rolling mean
- **Exponential Moving Average (EMA-30)**: 30-day exponentially weighted mean
- **Kalman Filter (2-State)**: Adaptive filter tracking price and velocity

### Learned Filters
- **LSTM**: 3-layer recurrent network (128 hidden units per layer)
- **Transformer**: Multi-head self-attention architecture (4 heads, 2 layers)

### Evaluation Metrics
- **RMSE**: Prediction accuracy
- **Lag Correlation**: Responsiveness (closer to 1.0 = less lag)
- **Direction Accuracy**: Percentage of correct up/down predictions
- **Traditional vs Learned**: Average performance comparison

### Dataset
- **Ticker**: AAPL (Apple Inc.)
- **Period**: 2015-2024 (10 years)
- **Split**: 80% training, 20% test
- **Sequence Length**: 60 days for neural networks

## What I Found

### The Article's Claims Were Partially Validated

The Kalman filter **did** win overall:
- **Best RMSE**: 4.7039 (Kalman-2State)
- **Best Lag**: 0.9905 (highly responsive)
- **Best Direction Accuracy**: 57.17% (LSTM)

The Kalman filter genuinely provides adaptive smoothing that responds to market changes while filtering noise.

### But Traditional Methods Dominated Learned Approaches

This was the surprising finding:

| Category | Average RMSE |
|----------|-------------|
| **Traditional Filters** | 7.0864 |
| **Learned Filters** | 20.9267 |

**Traditional filters outperformed neural networks by ~3x in prediction accuracy.**

### Why Did This Happen?

Looking at the lag analysis reveals what the models learned:

```
Kalman-2State: 0.9905
LSTM: 0.9903
EMA-30: 0.9718
SMA-30: 0.9535
Transformer: 0.4659
```

The LSTM essentially **learned to approximate the Kalman filter** through training, achieving similar responsiveness but with:
- 3x worse prediction accuracy
- GPU compute requirements
- Hyperparameter tuning needs
- No theoretical guarantees

The Transformer took a different approach (lower lag correlation suggests more predictive vs. reactive behavior), but performed even worse on this task.

## What This Suggests

### Problem Structure Matters More Than Model Sophistication

Financial price filtering appears to be a problem where:
1. The signal-to-noise ratio is low
2. The underlying dynamics are approximately linear
3. An optimal analytical solution exists (Kalman is provably optimal for linear-Gaussian systems)
4. Limited training data relative to model complexity

In such domains, classical methods that match the problem structure outperform universal approximators (neural networks) that must learn the structure from data.

### Direction Accuracy Is Sobering

Even the best filter (LSTM) only achieved **57.17% direction accuracy** - barely better than random on the actual trading decision (buy/hold/sell). This suggests:
- Price filtering ≠ profitable trading
- The "edge" from better smoothing is marginal
- Other factors (position sizing, risk management, execution) likely matter more

## What Could Be Wrong Here

I want to be transparent about limitations and alternative explanations:

### 1. **Single Asset, Single Period**
- Tested only on AAPL (2015-2024)
- Results may not generalize to other stocks, asset classes, or market regimes
- The 2015-2024 period was largely bullish with low-to-moderate volatility

### 2. **Hyperparameter Choices**
- Neural networks are sensitive to architecture and training decisions
- I used: 60-day sequences, 3 layers, 128 hidden units, 100 epochs
- Different choices might yield different results
- Traditional filters also have parameters (window=30 for SMA/EMA), but fewer

### 3. **Evaluation Metric Focus**
- Optimized for RMSE (point prediction accuracy)
- Trading strategies care more about direction and timing
- A filter with worse RMSE but better regime detection might be more useful

### 4. **Data Preprocessing**
- Neural networks trained on normalized data, traditional filters on raw prices
- Scaling choices affect learned representations
- Feature engineering (adding volume, volatility) might help neural networks

### 5. **Task Definition**
- One-step-ahead prediction is what I tested
- Multi-step forecasting or volatility estimation might favor different approaches
- Regime switching or structural break detection not evaluated

### 6. **Overfitting Risk**
- Kalman filter parameters were set manually, not optimized on test data
- If I had tuned Kalman on the test set, results would be invalid
- Neural networks trained only on training data, but architecture choices informed by domain knowledge

### 7. **Computational Resources**
- Trained on RTX 5090 GPU with 100 epochs
- More epochs, larger models, or extensive hyperparameter search might improve neural network performance
- But this raises the question: if classical methods work well out-of-the-box, why invest massive compute?

## What Needs More Investigation

To strengthen or refute these findings, future work should:

1. **Test across multiple assets**: Stocks, forex, commodities, crypto
2. **Test across regimes**: Bull markets, bear markets, high volatility periods, crises
3. **Hyperparameter search**: Grid search or Bayesian optimization for neural architectures
4. **Hybrid approaches**: Use Kalman for smoothing + neural networks for regime detection
5. **Alternative features**: Incorporate volume, order flow, sentiment, macro indicators
6. **Multi-step forecasting**: Beyond one-day-ahead predictions
7. **Trading simulation**: Test actual P&L with transaction costs, not just prediction metrics
8. **Ensemble methods**: Combine multiple filters weighted by recent performance

## Lessons Learned

1. **Simple ≠ Inferior**: The 1960s Kalman filter matched or beat 2020s architectures
2. **Match tools to problems**: Use the right amount of sophistication for the task
3. **Baselines matter**: Always compare against strong classical methods before claiming improvement
4. **Metrics vs Reality**: Good RMSE doesn't guarantee trading profit
5. **Intellectual honesty**: Report negative results - they're as valuable as positive ones

## Reproducing This Work

### Requirements
```bash
pip install yfinance pandas numpy matplotlib scikit-learn pykalman torch
```

### Hardware
- CPU: Works but slow (set `epochs=5` for testing)
- GPU: RTX 5090 or any CUDA-compatible GPU (set `epochs=100`)

### Running
```bash
jupyter notebook filter_comparison_FINAL.ipynb
```

All cells run sequentially. Total runtime: ~15 minutes on GPU, ~2 hours on CPU.

## Conclusion

The original article's claims about Kalman filters were substantiated - they do provide adaptive filtering superior to fixed-window moving averages. However, the implicit assumption that "more sophisticated = better" doesn't hold here. Deep learning approaches failed to outperform classical methods on this task.

This doesn't mean neural networks are bad for finance. It means:
- **Problem structure matters**
- **Simple analytical solutions can be optimal**
- **More research is needed to identify where complexity helps**

I learned as much from what didn't work as from what did. That's science.

## References

- Kalman, R.E. (1960). "A New Approach to Linear Filtering and Prediction Problems"
- Dataset: Yahoo Finance (via yfinance)

## License

MIT - Feel free to use, modify, and extend this work.

---

*Have questions or suggestions? Open an issue or PR. I'm especially interested in:*
- *Replication attempts on different assets*
- *Alternative neural network architectures*
- *Hybrid filtering approaches*
