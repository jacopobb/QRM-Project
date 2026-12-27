#Here we set all parameter that are the use in the other codes

file_path = '/Users/andrea/Desktop/QUANT RISK PROJ/Project final/FXdata/'

pairs = ['AUDCHF', 'CADCHF', 'EURCHF', 'GBPCHF', 'JPYCHF', 'USDCHF']

#Levels of the risk measures: alpha for VaR and MES, beta for CoVaR
alpha = 0.05
beta = 0.05

#Scaling index of the paper: the returns are multiplied by c^H
H = 0.5

#Number of returns in one day: 1440 = 1 minute, 288 = 5 minutes, 144 = 10 minutes
c_values = (1440, 288, 144)

#We skip the days with less than these minutes
min_minutes = 1200