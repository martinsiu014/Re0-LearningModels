import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    predict = int(input("enter the value of queue"))
    h_flow = load()
    corr_graph(h_flow)
    heat_map(h_flow)
    
    #(m,b) = linear_regression(h_flow)
    m,par=intercept_parameter(h_flow)
    MSE = loss_function(m,par,h_flow)
    R = R_square(h_flow,MSE)
    print(R)
    print(MSE)
    print(f"The equation is {m:.4f} x + {par:.7f},\n")
    
    try:
        x_min=h_flow["queue"].min()
        x_max=h_flow["queue"].max()
        x_range = np.array([x_min,x_max])
        y_range = (m * x_range) + par
        plt.scatter(h_flow.queue,h_flow.full_duration)
        plt.plot(x_range,y_range,color='red',label=f"Fit (R={R:.3f},MSE={MSE:.3f})")
        vertical(h_flow,m,par)
        ans = (m*predict) + par
        print(f"the duration may be {ans}")
        plt.show(block=True)
    except ValueError:
        print("m or b does not denfined")
    
    
def load(): #This function load the csv files into dataframe
    df1 = pd.read_csv("mon_full_24h.csv")
    df2 = pd.read_csv("tue_full_24h.csv")
    df3 = pd.read_csv("wed_full_24h.csv")
    df4 = pd.read_csv("thur_full_24h.csv")

#print(h_flow.describe())
    h_flow = pd.concat([df1,df2,df3,df4])
    h_flow["time"] = pd.to_datetime(h_flow["time"],format= "mixed").dt.time
    h_flow.head()
    return h_flow


#time = h_flow["time"].to_string
def corr_graph(h_flow):
    plt.scatter(h_flow["full_duration"],h_flow["queue"]) #scatter digram
    corr = h_flow.corr(numeric_only=True)
    print(corr)
#ns.heatmap(corr.to_numpy(),vmin=-0.85,vmax=0.8,linecolor="white",annot=True,cbar=True,cmap="tab20",linewidths=0.1)
#h_flow["time"] = pd.to_numeric(h_flow["time"], errors = 'coerce')
#h_flow = h_flow.dropna(subset=["time","full_duration"]).sort_values("time").reset_index(drop=True)
    plt.show()
    
def heat_map(h_flow): #heat map
    corr = h_flow.corr(numeric_only=True)
    sns.heatmap(corr.to_numpy(),vmin=-0.85,vmax=0.8,linecolor="white",annot=True,cbar=True,cmap="tab20",linewidths=0.1)
    plt.show()

def bar_graph(h_flow): #bar graph
    plt.bar(h_flow["time"].astype(str),h_flow["full_duration"])
    plt.show()


def loss_function(m,b,p): #basically it follows the root mean square method:(y-y_hat)**2/(the total samples)  (degree of freedom = N,so it divided the total samples{N})
    total_error = 0
    n = len(p)
    for i in range(0,n):
        x = p.iloc[i].queue           #It read each item inside the dataframe
        y = p.iloc[i].full_duration
        total_error = total_error + (y - (m * x + b))**2  #adding the errors up
    total_error = total_error/(float(n))
    return total_error

def R_square(df,mse):             #R^2 is equals to 1 - (y-y_hat)**2/(y-y_mean)**2
    y = df["full_duration"]
    R = 1-(mse/y.var(ddof=0))  #var is the variance of y (ddof means delta of degree of freedom,setting it to be 0 means the summation(x-x_hat)**2/(N-0) 
    return R

def vertical(df,m,b):   #it plots the best fit lines by only consider the maximum and minimum points
    x=df["queue"]
    y_hat =df["full_duration"]
    y = m*x + b
    plt.vlines(x=x,ymin=y_hat,ymax=y,color='red',linestyle='--') #x is constant
    

def grad_descent(m_now,b_now,points,L): #The mathmatical expression is derived by partial derivatives with preseptive to m and b
    m_gradient = 0
    b_gradient = 0
    n= len(points)
    
    for i in range(n):
        x = points.iloc[i].queue
        y = points.iloc[i].full_duration
        
        m_gradient = m_gradient + (-2/n) * x * (y - (m_now * x + b_now)) #dl/dm
        b_gradient = b_gradient + (-2/n) * (y - (m_now * x + b_now))     #dl/db
        
    m = m_now - m_gradient * L
    b = b_now - b_gradient * L
    return m,b
    


def intercept_parameter(df):
    x= df["queue"]
    y= df["full_duration"]
    m = x.cov(y)/x.var()                #slope = (x-x_mean)(y-y_mean)/(x-x_mean)**2
    par = y.mean() - (m*x.mean())
    return m,par
        
    


    
    
if __name__ == '__main__':
    main()
    
    



  


  


