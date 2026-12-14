import pandas as pd
import numpy as np
import yfinance as yf



#Calcuate Returns (Daily)

closing_prices_df = pd.read_csv("Data Files/stock_data.csv", index_col=0, parse_dates=True)

print("Historical Closing Prices:\n", closing_prices_df.head(10))
print("\nDimensions:\n", closing_prices_df.shape)

returns_df = closing_prices_df.pct_change(fill_method=None)
returns_df = returns_df.dropna()
print("\nDaily Return (%):\n", returns_df.head(10)*100)



#Calculate Stock Performance Stats (Return and Volatility)

daily_returns_avg_df = returns_df.mean()
print("\nDaily Return Average (%):\n", daily_returns_avg_df.head(10)*100)

annualized_returns_df = daily_returns_avg_df *252 #avg. trading days/year
print("\nAnnualized Returns (%):\n", annualized_returns_df*100)

daily_std = returns_df.std()
annual_std = daily_std*np.sqrt(252)
print("\nAnnualized Volatility (%):\n",annual_std*100)

stats_df = pd.DataFrame({"Daily Return Average":daily_returns_avg_df, "Annualized Return":annualized_returns_df,"Annualized Volatility":annual_std})
print("\nPerformance Stats (%):\n",stats_df*100)



#Covariance and Correlation Matrices

covar_df = returns_df.cov() *252
corr_df = returns_df.corr()
print("\nAnnualized Covariance Matrix:\n",covar_df)
print("\nCorrelation Matrix:\n",corr_df)

#Portfolio: Equal Weights
equal_weights = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
equal_weight_ER = np.dot(equal_weights, annualized_returns_df)
equal_weight_STD = np.sqrt(np.dot(equal_weights.T, np.dot(covar_df,equal_weights)))

rfr = 0.0331 #average 3month US Treasury bill rate (risk free rate) from Jan 2021- Jan 2026 
equal_weight_sharpe_ratio = (equal_weight_ER - rfr) / equal_weight_STD

print("\nEqually Weighted Portfolio Stats:")
print(f"Expected Annual Return (%): {equal_weight_ER*100}")
print(f"Annualized Volatility (%): {equal_weight_STD*100}")
print(f"Sharpe Ratio: {equal_weight_sharpe_ratio}")



#Portfolio: Random Weights Simulation

number_of_simulations = 50000
simulated_portfolios_df = []

for i in range (number_of_simulations):
    random_weights = np.random.random(10)
    normalized_random_weights = random_weights / np.sum(random_weights)
    random_weight_ER = np.dot(normalized_random_weights, annualized_returns_df)
    random_weight_STD = np.sqrt(np.dot(normalized_random_weights.T, np.dot(covar_df,normalized_random_weights)))
    random_weight_sharpe_ratio = (random_weight_ER - rfr) / random_weight_STD

    simulated_portfolios_df.append([random_weight_ER, random_weight_STD, random_weight_sharpe_ratio])

simulated_portfolios_df = pd.DataFrame(simulated_portfolios_df, columns = ["Return", "Volatility", "Sharpe Ratio"])
print(f"\n{number_of_simulations} simulations conducted:\n", simulated_portfolios_df.head(10))



# Plot of Portfolio: Random Weights Simulation  

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 10))

scatter_plot = plt.scatter(simulated_portfolios_df["Volatility"],simulated_portfolios_df["Return"],c=simulated_portfolios_df["Sharpe Ratio"],cmap="plasma",alpha=0.25)

plt.colorbar(scatter_plot, label="Sharpe Ratio")
plt.xlabel("Annualized Volatility")
plt.ylabel("Annualized Expected Return")
plt.title("Random Portfolio Simulation")

plt.grid(True, alpha=0.25)
plt.show()



#Optimize: Minimizing Voliatility (STD)

from scipy.optimize import minimize

def weight_constraint_check(weight):
    return np.sum(weight) - 1
constraints_dict = {"type": "eq", "fun": weight_constraint_check}

positive_weights_range = ((0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1))

covar_array = np.array(covar_df)
def calc_portfolio_STD(weight):
    STD = np.sqrt(np.dot(weight.T, np.dot(covar_array,weight)))
    return STD

min_STD = minimize (calc_portfolio_STD,equal_weights, method= "SLSQP", bounds= positive_weights_range, constraints= constraints_dict) #SLSQP: Sequential Least Squares Programming
print("\nSTD Minimization Success Status:", min_STD.success)

annualized_returns_array = np.array(annualized_returns_df)

optimal_weights = min_STD.x
optimal_return = np.dot(optimal_weights, annualized_returns_array)
optimal_STD = calc_portfolio_STD(optimal_weights) #min_STD
optimal_sharpe_ratio = (optimal_return - rfr) / optimal_STD

print("\nOptimal Portfolio (Minimizing Volatility):")

tickers = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "JPM", "ISRG", "LMT", "CVS", "CNP"]

ticker_weight_DICT = {}
for i in range (10):
    ticker_weight_DICT[tickers[i]] = round(float(optimal_weights[i] *100),2)
print("Asset Weights:", ticker_weight_DICT)

print("ER:", round(optimal_return*100,2))
print("STD:", round(optimal_STD*100,2))
print("Sharpe Ratio:", round(optimal_sharpe_ratio,2))



#Optimize: Maximizing Sharpe Ratio/ Minimizing Negative Sharpe Ratio (ER-rfr)/STD

def calc_neg_sharpe_ratio(weight):
    ER = np.dot(weight, annualized_returns_array)
    STD = np.sqrt(np.dot(weight.T, np.dot(covar_array,weight)))
    sharpe_ratio = (ER-rfr)/STD
    return -sharpe_ratio

max_sharpe_ratio = minimize(calc_neg_sharpe_ratio,equal_weights, method= "SLSQP", bounds= positive_weights_range, constraints= constraints_dict) #SLSQP: Sequential Least Squares Programming
print("\nSharpe Ratio Maximization Success Status:", max_sharpe_ratio.success)

max_sharpe_weights = max_sharpe_ratio.x
optimal_return_max_sharpe = np.dot(max_sharpe_weights, annualized_returns_array)
optimal_STD_max_sharpe = calc_portfolio_STD(max_sharpe_weights)
optimal_sharpe_ratio_max_sharpe = (optimal_return_max_sharpe - rfr) / optimal_STD_max_sharpe

print("\nOptimal Portfolio (Max Sharpe):")

ticker_weight_max_sharpe_DICT = {}
for i in range(10):
    ticker_weight_max_sharpe_DICT[tickers[i]] = round(float(max_sharpe_weights[i] * 100), 2)
print("Asset Weights:", ticker_weight_max_sharpe_DICT)

print("ER:", round(optimal_return_max_sharpe * 100, 2), "%")
print("STD:", round(optimal_STD_max_sharpe * 100, 2), "%")
print("Sharpe Ratio:", round(optimal_sharpe_ratio_max_sharpe, 2))



#Summary of Equal Weights vs Min STD vs Max Sharpe Ratio Portfolios

summary_portfolios_df = pd.DataFrame({"Expected Return": [equal_weight_ER*100, optimal_return*100, optimal_return_max_sharpe*100], 
                                      "Volatility": [equal_weight_STD*100, optimal_STD*100, optimal_STD_max_sharpe*100],
                                      "Sharpe Ratio": [equal_weight_sharpe_ratio, optimal_sharpe_ratio, optimal_sharpe_ratio_max_sharpe]},

                                    index = ["Equal Weights", "Minimized Volatility", "Maximized Sharpe Ratio"])

for i in range(10):
    summary_portfolios_df[tickers[i]] = [equal_weights[i]*100, optimal_weights[i]*100, max_sharpe_weights[i]*100] #add new column for each ticker for weights

summary_portfolios_df.to_csv("Data Files/portfolio_comparison_summary.csv")
print("\nSummary of Portfolios:")
print(round(summary_portfolios_df,2))



#Calculate Efficient Frontier (Max ER for given STD = Min STD for given ER)
target_returns = np.linspace(optimal_return, max(annualized_returns_array),100) #start (min STD scenario), max, #of evenly spaced targets

def target_return_check(weight): #check weights give the target return
    return np.dot(weight, annualized_returns_array) - target_return #defined in for loop below - function not called until reach for loop
target_constraint = {"type":"eq", "fun":target_return_check}

eff_front_ER = []
eff_front_STD = []

for target_return in target_returns:
    eff_front_min_STD= minimize(calc_portfolio_STD, equal_weights, method = "SLSQP", bounds = positive_weights_range, constraints = (constraints_dict, target_constraint))
    if eff_front_min_STD.success == True:
        eff_front_weights = eff_front_min_STD.x
        eff_front_ER.append(np.dot(eff_front_weights,annualized_returns_array))
        eff_front_STD.append(np.sqrt(np.dot(eff_front_weights.T, np.dot(covar_array,eff_front_weights))))

#print("\n Successful portfolios:", len(eff_front_ER))



#Plot 3 Portfolio Scenarios Against Random Weights Simluation Plot + Efficient Frontier
plt.figure(figsize=(10, 10))
#original plot of random simulations
scatter_plot_optimal = plt.scatter(simulated_portfolios_df["Volatility"],simulated_portfolios_df["Return"],c=simulated_portfolios_df["Sharpe Ratio"],cmap="plasma",alpha=0.25)

#add 3 scenarios as points
plt.scatter(equal_weight_STD, equal_weight_ER, color="cyan", s=120, marker="*", label="Equal Weights")
plt.scatter(optimal_STD, optimal_return, color="deeppink", s=120, marker="*", label="Minimize Volatility")
plt.scatter(optimal_STD_max_sharpe, optimal_return_max_sharpe, color="chartreuse", s=120, marker="*", label="Maximize Sharpe Ratio")

#add eff frontier
plt.plot(eff_front_STD, eff_front_ER, color = "blue", linewidth = 1, label = "Efficient Frontier")

plt.colorbar(scatter_plot_optimal, label="Sharpe Ratio")
plt.xlabel("Annualized Volatility")
plt.ylabel("Annualized Expected Return")
plt.title("Random Simulations vs Optimal Portfolios")

plt.legend()
plt.grid(True, alpha=0.25)

plt.savefig("Data Files/efficient_frontier.png", dpi = 300, bbox_inches = "tight")

plt.show()