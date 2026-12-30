#Here we set all parameter that are the use in the other codes

file_path = '/Users/andrea/Desktop/QUANT RISK PROJ/Project final/FXdata/'

pairs = ['AUDCHF', 'CADCHF', 'EURCHF', 'GBPCHF', 'JPYCHF', 'USDCHF']

#Levels of the risk measures: alpha for VaR and MES, beta for CoVaR
alpha = (0.05, 0.025, 0.01)
beta = (0.05, 0.025, 0.01)

#Scaling index of the paper: the returns are multiplied by c^H
H = 0.5

#Number of returns in one day: 1440 = 1 minute, 288 = 5 minutes, 144 = 10 minutes
c_values = (1440, 288, 144)

#We skip the days with less than these minutes
min_minutes = 1200

#Parameters of the simulation, the same of the paper: daily variances of the returns, correlation and variances of the noise
var_x1 = 2e-5
var_x2 = 4e-5
rho = 0.5
var_u1 = 1e-8
var_u2 = 1.5e-8
n_days = 1000
#Degrees of freedom of the t distribution
dof = 5
seed = 42

#Pairs used to estimate the parameters of the simulation from our data: the first is in crisis
pair_x1 = 'GBPCHF'
pair_x2 = 'EURCHF'

#Test A: number of returns in one day, from 1000 to 2500 (1440 is the one of our data)
n_values = (1000, 1100, 1200, 1300, 1400, 1440, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500)

#Test B: values of c with n = 1440, they are all divisors of 1440
c_test = (1440, 720, 480, 360, 288, 240, 180, 144, 120, 96, 80, 72, 60, 48, 36, 24)

#Benchmark models: number of daily returns used to estimate HS and DCC-GARCH, up to and including the day
window = 3401

#Backtesting: benchmark of the test and significance level of the colors
benchmark = 'DCC-n'
sig_level = 0.10

#Robustness: days removed from the estimation of HS and DCC-GARCH (15/01/2015: the SNB removes the floor of EURCHF)
black_swans = ('2015-01-15',)

#Out-of-sample forecasts: days before t used for the estimation, and how often we estimate the parameters again
window_oos = 3400
refit_days = 25
