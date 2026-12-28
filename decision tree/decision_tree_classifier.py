import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch

path = "Occupancy_Estimation.csv"
df = pd.read_csv(path)
df = df.drop("S6_PIR",axis=1) #drop the data which is not needed
df = df.drop("S7_PIR",axis=1)
df["Temp_mean"] = df[['S1_Temp','S2_Temp','S3_Temp','S4_Temp']].mean(axis=1)    #calculate the mean of all sensor on one item (e.g. temperature)
df["Light_mean"] = df[['S1_Light','S2_Light','S3_Light','S4_Light']].mean(axis=1)
df["Sound_mean"] = df[['S1_Sound','S2_Sound','S3_Sound','S4_Sound']].mean(axis=1)
df = df.drop(['S1_Temp', 'S2_Temp', 'S3_Temp', 'S4_Temp', 'S1_Light',
       'S2_Light', 'S3_Light', 'S4_Light', 'S1_Sound', 'S2_Sound', 'S3_Sound',
       'S4_Sound','Date','Time'],axis=1)
df = df.rename(columns={'S5_CO2':'CO2'})
df = df.rename(columns={'S5_CO2_Slope':'CO2_slope'})
df = df.apply(pd.to_numeric,errors='coerce')  #rename variable to simpler form
df = df.dropna()

x , y = df.drop("Room_Occupancy_Count",axis=1).to_numpy(), df["Room_Occupancy_Count"].astype(int).to_numpy()
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=1) #split data
print(x_train.shape,y_train.shape,x_test.shape,y_test.shape)


class Node:
    def __init__(self,feature_index=None,threshold=None,info_gain=None,left=None,right=None,value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.info_gain = info_gain
        self.left = left
        self.right = right
        self.value = value
        


class DecisionTree:
    def __init__(self,min_sample_split=5,max_depth=5):
        self.min_sample_split = min_sample_split
        self.max_depth = max_depth
    
    
    def grow_tree(self,dataset,current_depth=0):
        X , y = dataset[:,:-1] , dataset[:,-1]
        n_sample , n_features = X.shape
        
        if (n_sample >= self.min_sample_split) and (current_depth < self.max_depth):
            best_split =self.best_split(dataset, n_features)
            
            if best_split["info_gain"] > 0:
                left_node = self.grow_tree(best_split["left_dataset"],current_depth+1)
                right_node = self.grow_tree(best_split["right_dataset"],current_depth+1)
                
                return Node(best_split["features_index"], best_split["threshold"], best_split["info_gain"], left_node, right_node)
        left_values = Counter(y).most_common(1)[0][0]
        return Node(value=left_values)
    
    def best_split(self, dataset, n_features):
            best_split = {"features_index": None,"threshold": None, "info_gain": -1, "left_dataset" : None , "right_dataset": None}
            
            for features_index in range(n_features):
                features_values = dataset[:, features_index]
                threshold = np.unique(features_values)
                
                for threshold in threshold:
                    left_dataset , right_dataset = self.split(dataset, features_index, threshold)
                    
                    if len(left_dataset) and len(right_dataset):
                        parent_y , left_y ,right_y = dataset[:,-1] ,left_dataset[:,-1],right_dataset[:,-1]
                        
                        info_gain = self.information_gain(parent_y , left_y , right_y)
                        
                        if (info_gain > best_split["info_gain"]) and best_split:
                            best_split["features_index"] =features_index
                            best_split["threshold"] = threshold
                            best_split["info_gain"] = info_gain
                            best_split["left_dataset"] = left_dataset
                            best_split["right_dataset"] = right_dataset
            return best_split
        
    def split(self, dataset , features_index, threshold):                 #spliting the data by the threshold
        left_dataset = dataset[ dataset[:,features_index] <= threshold ]
        right_dataset = dataset[ dataset[:,features_index] > threshold ]
        return left_dataset , right_dataset
        
    def information_gain(self,parent_y,left_y,right_y):
        left_weight = len(left_y)/ len(parent_y)
        right_weight = len(right_y) / len(parent_y)
            
        information_gain = self.entropy(parent_y) - ( ( left_weight * self.entropy(left_y)  ) + ( right_weight * self.entropy(right_y) ) )
        return information_gain
        
    def entropy(self,y):
        entropy = 0.0
            
        labels = np.unique(y)
        
        for label in labels:
            p = np.sum(y == label)/len(y)
            entropy +=  -p * np.log2(p)
                
        return entropy

        
    def fit(self,x,y):
        dataset = np.concatenate([x,y.reshape(-1,1)],axis=1)
        self.root = self.grow_tree(dataset)
        
    def predict(self,x):
        predictions = [self.predict_class(row,self.root) for row in x]
        return np.array(predictions)
        
    def predict_class(self, row,node):
        if node.value != None:
            return node.value
            
        feature_value = row[node.feature_index]
        if feature_value <= node.threshold:
            return self.predict_class(row, node.left)
        else:
            return self.predict_class(row, node.right)

    def print_tree(self,node,features_name, indent=""):
        if node.value is not None:
            print(indent +"class:",node.value)
            return
        print(indent+f"{features_name[node.feature_index]}" + f"<= {node.threshold:.2f}"+f"(IG={node.info_gain:.3f})")
        print(indent+"|─── yes:")
        self.print_tree(node.left, features_name,indent+"| ")
        print(indent+"└── no:")
        self.print_tree(node.right, features_name,indent+"  ")

    def tree_drawing(self,features_name):

        def tree_plot(node,x,y,gap):
            if node.value is not None:
               criteria_text = "class" + str(node.value)
               color = "red"

            else:
                criteria_text = f"{features_name[node.feature_index]} <= {node.threshold:.2f} (IG={node.info_gain:.2f})"
                color = "green"

            plt.text(x,y,criteria_text,color=color,ha="center",bbox=dict(edgecolor="black",facecolor="white"))

            if node.value is None:
                left_x = x - gap
                right_x = x + gap
                child_y = y - 1

                plt.plot([x,left_x],[y,child_y])
                plt.plot([x,right_x],[y,child_y])

                tree_plot(node.left, left_x, child_y,gap/2)
                tree_plot(node.right, right_x, child_y,gap/2)

        plt.figure(figsize=(40,20))
        tree_plot(self.root,0,0,70)
        plt.axis("off")

def confusion(y_pred,y_true):
    correct=0
    y_true = y_true.long()
    y_pred = y_pred.long()
    confusion = torch.zeros((4,4),dtype=torch.float32)
    for i,actual in enumerate(y_true):
        confusion[actual,y_pred[i]] += 1
    for i in range(len(confusion)):
        correct += confusion[i,i]
    acc = confusion.diag().sum()/confusion.sum()
    return confusion,acc


        
dt = DecisionTree(min_sample_split=2, max_depth=3)
dt.fit(x_train,y_train)
y_train_pred = dt.predict(x_train)
y_test_pred = dt.predict(x_test)

test_cm,test_acc = confusion(torch.from_numpy(y_test_pred),torch.from_numpy(y_test))
train_cm,train_acc = confusion(torch.from_numpy(y_train_pred),torch.from_numpy(y_train))

fig,axes= plt.subplots(1,2,figsize=(14,8))
axes[0].imshow(test_cm,cmap="Blues")
axes[0].set_title("Test")
axes[1].imshow(train_cm,cmap="Reds")
axes[1].set_title("Train")

for i in range(4):
    for j in range(4):
        axes[0].text(j,i,test_cm[i,j].item(),ha="center",va="center")

for i in range(4):
    for j in range(4):
        axes[1].text(j,i,train_cm[i,j].item(),ha="center",va="center")
plt.tight_layout()

print(test_acc, train_acc)
dt.print_tree(dt.root,df.drop("Room_Occupancy_Count",axis=1).columns.to_list())
dt.tree_drawing(df.drop("Room_Occupancy_Count",axis=1).columns.to_list())
plt.show()




    

