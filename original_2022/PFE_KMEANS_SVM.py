# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 20:04:43 2022

@author: LENOVO
"""

import matplotlib.pyplot as plt
import scipy.io 
import statistics
import numpy as np
from scipy.stats import kurtosis
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn import svm    		
from sklearn.metrics import classification_report
from sklearn import metrics
from sklearn.svm import SVC
from sklearn.cluster import KMeans 
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_curve, auc
from tkinter import *
from tkinter import ttk
from PIL import Image, ImageTk 

mat_A=scipy.io.loadmat('C:/Users/LENOVO/Desktop/PFE/base de donnee/A.mat')
ndata_A=mat_A['dataA']
data_A=ndata_A.reshape(-1)

mat_B=scipy.io.loadmat('C:/Users/LENOVO/Desktop/PFE/base de donnee/B.mat')
ndata_B=mat_B['dataB']
data_B=ndata_B.reshape(-1)

mat_C=scipy.io.loadmat('C:/Users/LENOVO/Desktop/PFE/base de donnee/C.mat')
ndata_C=mat_C['dataC']
data_C=ndata_C.reshape(-1)

mat_D=scipy.io.loadmat('C:/Users/LENOVO/Desktop/PFE/base de donnee/D.mat')
ndata_D=mat_D['dataD']
data_D=ndata_D.reshape(-1)

mat_E=scipy.io.loadmat('C:/Users/LENOVO/Desktop/PFE/base de donnee/E.mat')
ndata_E=mat_E['dataE']
data_E=ndata_E.reshape(-1)

def segmentation(data):
    x=0
    y=1000
    list=[]
    while y < len(data):
        d=data[x:y]
        x=y+1
        y=y+1000
        list.append(d)
    return(list)

def calcul_attribut(l):
    moyenne=statistics.mean(l)
    e_t=statistics.pstdev(l,moyenne)
    vari=statistics.pvariance(l,moyenne)
    kurt=kurtosis(l)
    per=np.percentile(l,75)

    attribut=[moyenne,e_t,vari,kurt,per]
    return(attribut)


def list_attribut(l):
    att=[]
    for x in l:
        s=calcul_attribut(x)
        att.append(s)
    return(att)

def plot_roc_curve(fper, tper):
    plt.plot(fper, tper, color='red', label='ROC')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic Curve')
    plt.legend()
    plt.show()
"""
def Classification_svm(X,Y):
    accuracy_list=[]
    specificity_list=[]
    sensitivity_list=[]
   
    for i in range(100):
        print('**************************************: ', i)
        seed=i
        test_size=0.33
        X_train, X_test, y_train, y_test= train_test_split(X,Y,test_size=test_size,random_state=seed, stratify=Y)
        scaler = preprocessing.StandardScaler().fit(X_train) #calcule la norme(ecart type) et la moyenne qui seront utiliser pour la standardisation
        X_train=scaler.transform(X_train)#effectue la standardisation par centrage et mise a l'echelle z=(x-moyenne)/norme
        X_test=scaler.transform(X_test)
        
        classifier=svm.SVC(kernel='linear',random_state=0)
        classifier.fit(X_train, y_train)

        y_pred = classifier.predict(X_test)

        cm1 = metrics.confusion_matrix(y_test, y_pred)
        print('Confusion Matrix : \n', cm1)
        total1=sum(sum(cm1))
        accuracy1=(cm1[0,0]+cm1[1,1])/total1
        sensitivity1 = cm1[1,1]/(cm1[1,0]+cm1[1,1])
        specificity1 = cm1[0,0]/(cm1[0,0]+cm1[0,1])
        fpr, tpr, thresholds = roc_curve(y_test, y_pred)
        plot_roc_curve(fpr, tpr)        
        
        accuracy_list.append(accuracy1)
        sensitivity_list.append(sensitivity1)
        specificity_list.append(specificity1)

    accuracy_mean=np.mean(accuracy_list)
    sensitivity_mean=np.mean(sensitivity_list)
    Specitivity_mean=np.mean( specificity_list)
    
    print("accuracy:",accuracy_mean)
    print("sensitivity:",sensitivity_mean)
    print("specificity:",Specitivity_mean)

    erreur=sum(y_pred!=y_test)
    print("le nombre d'erreur est: ",erreur)
    return(accuracy_mean,sensitivity_mean,Specitivity_mean,erreur)
"""

def classification_kmeans(X,Y):
    accuracy_list=[]
    specificity_list=[]
    sensitivity_list=[]
    error_list=[]


    for i in range(100):
        print('**************************************: ', i)
        seed=i
        test_size=0.33
        X_train, X_test, y_train, y_test= train_test_split(X,Y,test_size=test_size,random_state=seed, stratify=Y)
        scaler = preprocessing.StandardScaler().fit(X_train)
        X_train=scaler.transform(X_train)
        X_test=scaler.transform(X_test)
        
        kmeans=KMeans(n_clusters=2).fit(X_train,y_train)
        y_pred=kmeans.predict(X_test,y_test)
        erreur=sum(y_pred!=y_test)
        cm1 = metrics.confusion_matrix(y_test, y_pred)
        print('Confusion Matrix : \n', cm1)
        total1=sum(sum(cm1))
        accuracy1=(cm1[0,0]+cm1[1,1])/total1
        #print("accuracy:",accuracy1)
        sensitivity1 = cm1[1,1]/(cm1[1,0]+cm1[1,1])
        #print("sensitivity:",sensitivity1)
        specificity1 = cm1[0,0]/(cm1[0,0]+cm1[0,1])
        #print("specificity:",specificity1)
        
        fpr, tpr, thresholds = roc_curve(y_test, y_pred)
        plot_roc_curve(fpr, tpr)
        
        accuracy_list.append(accuracy1)
        sensitivity_list.append(sensitivity1)
        specificity_list.append(specificity1)
        error_list.append(erreur)
    accuracy_mean=np.mean(accuracy_list)
    sensitivity_mean=np.mean(sensitivity_list)
    Specitivity_mean=np.mean( specificity_list)
    error_mean=np.mean(error_list)


    print("accuracy:",accuracy_mean)
    print("sensitivity:",sensitivity_mean)
    print("specificity:",Specitivity_mean)

   
    print("le nombre d'erreur est :",error_mean)
    return(accuracy_mean,sensitivity_mean,Specitivity_mean,error_mean)

   


def affiche():
    newWindow11=Toplevel(root)
    newWindow11.config(background='white')
    Lall=Label(newWindow11,text="Veuillez choisir le signal à afficher")
    Lall.config(bg='white', fg='blue')
    bouton1=Button(newWindow11, text="A :  Sain   yeux   ouvert ",fg='black',bg='white',  command=Affiche_A)
    bouton2=Button(newWindow11, text="B :   Sain   yeux   fermé ",fg='black',bg='white',  command=Affiche_B)
    bouton3=Button(newWindow11, text="C :    Hors   crise  -  FH  ", fg='black',bg='white',  command=Affiche_C)
    bouton4=Button(newWindow11, text="D  :    Hors   crise   -   EZ",fg='black',bg='white', command=Affiche_D)
    bouton5=Button(newWindow11,text="E  :     Crise     -    EZ       ",fg='black',bg='white', command=Affiche_E)
    Lall.pack()
    bouton1.pack()
    bouton2.pack()
    bouton3.pack()
    bouton4.pack()
    bouton5.pack()
    
def Affiche_A():
    newWindow1 = Toplevel(root,width=400,height=300)
    image = Image.open('C:\\Users\\LENOVO\\Desktop\\PFE\\code\\image signaux\\A.png') 
    photo = ImageTk.PhotoImage(image) 
    canvas = ttk.Label(newWindow1, image=photo) 
    canvas.place(x=0, y=0)
    newWindow1.mainloop()
    
   
def Affiche_B():
    newWindow12 = Toplevel(root, width=400,height=300)
    image = Image.open('C:\\Users\\LENOVO\\Desktop\\PFE\\code\\image signaux\\B.png') 
    photo = ImageTk.PhotoImage(image) 
    canvas = ttk.Label(newWindow12, image=photo) 
    canvas.place(x=0, y=0)
    newWindow12.mainloop()
    
def Affiche_C():
    newWindow13 = Toplevel(root,width=400,height=300)
    image = Image.open('C:\\Users\\LENOVO\\Desktop\\PFE\\code\\image signaux\\C.png') 
    photo = ImageTk.PhotoImage(image) 
    canvas = ttk.Label(newWindow13, image=photo) 
    canvas.place(x=0, y=0)
    newWindow13.mainloop()
    
def Affiche_D():
    newWindow14 = Toplevel(root,width=400,height=300)
    image = Image.open('C:\\Users\\LENOVO\\Desktop\\PFE\\code\\image signaux\\A.png') 
    photo = ImageTk.PhotoImage(image) 
    canvas = ttk.Label(newWindow14, image=photo) 
    canvas.place(x=0, y=0)
    newWindow14.mainloop()
    
def Affiche_E():
    newWindow15 = Toplevel(root,width=400,height=300)
    image = Image.open('C:\\Users\\LENOVO\\Desktop\\PFE\\code\\image signaux\\E.png') 
    photo = ImageTk.PhotoImage(image) 
    canvas = ttk.Label(newWindow15, image=photo) 
    canvas.place(x=0, y=0)
    newWindow15.mainloop()
    
    

def resultat():
    newWindow2=Toplevel(root)
    newWindow2.config(background='white')
    ll=Label(newWindow2,text="Veuillez choisir le type de  classification a effectuer :")
    ll.config(bg='white',fg='blue')
    bout=Button(newWindow2,text="Kmeans",fg='black',bg='white',command=kkmeans)
    boutt=Button(newWindow2,text="SVM",fg='black',bg='white',command=ssvm)
    ll.pack()
    bout.pack()
    boutt.pack()
   

def kkmeans():
    newWindow22=Toplevel(root)
    newWindow22.config(background='white')
    lll=Label(newWindow22,text="Veuillez choisir la classification a effectuer:")
    lll.config(bg='white',fg='blue')
    bouton1=Button(newWindow22, text="A-E",fg='black',bg='white',  command=rAE_Kmeans)
    bouton2=Button(newWindow22, text="B-E",fg='black',bg='white',  command=rBE_Kmeans)
    bouton3=Button(newWindow22, text="C-E",fg='black',bg='white', command=rCE_Kmeans)
    bouton4=Button(newWindow22, text="D-E",fg='black',bg='white',  command=rDE_Kmeans)
    lll.pack()
    bouton1.pack()
    bouton2.pack()
    bouton3.pack()
    bouton4.pack()
    
    
def ssvm():
    newWindow23=Toplevel(root)
    newWindow23.config(background='white')
    llll=Label(newWindow23,text="Veuillez choisir la classification a effectuer:")
    llll.config(bg='white',fg='blue')
    bouton5=Button(newWindow23, text="A-E",fg='black',bg='white',  command=rAE_Svm)
    bouton6=Button(newWindow23, text="B-E",fg='black',bg='white', command=rBE_Svm)
    bouton7=Button(newWindow23, text="C-E",fg='black',bg='white',  command=rCE_Svm)
    bouton8=Button(newWindow23, text="D-E",fg='black',bg='white', command=rDE_Svm)
    llll.pack()
    bouton5.pack()
    bouton6.pack()
    bouton7.pack()
    bouton8.pack()
    
    
def rAE_Kmeans():
    newWindow3=Toplevel(root)
    newWindow3.config(background='white')
    labelExemple=Label(newWindow3, text="Les resultats de  classification sont:")
    labelExemple.config(bg='white',fg='blue')
    accuracylabel=Label(newWindow3,text="Accuracy:"+str(accuracy_kmeans_AE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow3,text="Sensitivity :"+str(sensitivity_kmeans_AE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow3,text="Specificity :"+str(specificity_kmeans_AE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow3,text="Nombre d'erreur:"+str(erreur_kmeans_AE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
    
def rBE_Kmeans():
    newWindow4=Toplevel(root)
    newWindow4.config(background='white')
    labelExemple=Label(newWindow4, text="Les resultats de classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow4,text="Accuracy :"+str(accuracy_kmeans_BE))
    accuracylabel.config(bg='white',)
    sensitivitylabel=Label(newWindow4,text="Sensitivity :"+str(sensitivity_kmeans_BE))
    sensitivitylabel.config(bg='white',)
    specificitylabel=Label(newWindow4,text="Specificity :"+str(specificity_kmeans_BE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow4,text="Nombre d'erreur :"+str(erreur_kmeans_BE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
    
def rCE_Kmeans():
    newWindow5=Toplevel(root)
    newWindow5.config(background='white')
    labelExemple=Label(newWindow5, text="Les resultats de  classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow5,text="Accuracy:"+str(accuracy_kmeans_CE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow5,text="Sensitivity"+str(sensitivity_kmeans_CE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow5,text="Specificity"+str(specificity_kmeans_CE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow5,text="Nombre d'erreur"+str(erreur_kmeans_CE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
        
    
    
def rDE_Kmeans():
    newWindow6=Toplevel(root)
    newWindow6.config(background='white')
    labelExemple=Label(newWindow6, text="Les resultats de classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow6,text="Accuracy :"+str(accuracy_kmeans_DE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow6,text="Sensitivity :"+str(sensitivity_kmeans_DE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow6,text="Specificity :"+str(specificity_kmeans_DE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow6,text="Nombre d'erreur :"+str(erreur_kmeans_DE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()

    
def rAE_Svm():
    newWindow7=Toplevel(root)
    newWindow7.config(background='white')
    labelExemple=Label(newWindow7, text="Les resultats de  classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow7,text="Accuracy :"+str(accuracy_svm_AE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow7,text="Sensitivity :"+str(sensitivity_svm_AE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow7,text="Specificity :"+str(specificity_svm_AE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow7,text="Nombre d'erreur :"+str(erreur_svm_AE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
    
    
def rBE_Svm():
    newWindow8=Toplevel(root)
    newWindow8.config(background='white')
    labelExemple=Label(newWindow8, text="Les resultats de  classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow8,text="Accuracy :"+str(accuracy_svm_BE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow8,text="Sensitivity :"+str(sensitivity_svm_BE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow8,text="Specificity :"+str(specificity_svm_BE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow8,text="Nombre d'erreur :"+str(erreur_svm_BE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
    
def rCE_Svm():
    newWindow9=Toplevel(root)
    newWindow9.config(background='white')
    labelExemple=Label(newWindow9, text="Les resultats de  classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow9,text="Accuracy :"+str(accuracy_svm_CE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow9,text="Sensitivity :"+str(sensitivity_svm_CE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow9,text="Specificity :"+str(specificity_svm_CE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow9,text="Nombre d'erreur :"+str(erreur_svm_CE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
    
def rDE_Svm():
    newWindow10=Toplevel(root)
    newWindow10.config(background='white')
    labelExemple=Label(newWindow10, text="Les resultats de  classification sont:")
    labelExemple.config(fg='blue',bg='white')
    accuracylabel=Label(newWindow10,text="Accuracy :"+str(accuracy_svm_DE))
    accuracylabel.config(bg='white')
    sensitivitylabel=Label(newWindow10,text="Sensitivity :"+str(sensitivity_svm_DE))
    sensitivitylabel.config(bg='white')
    specificitylabel=Label(newWindow10,text="Specificity :"+str(specificity_svm_DE))
    specificitylabel.config(bg='white')
    errorlabel=Label(newWindow10,text="Nombre d'erreur :"+str(erreur_svm_DE))
    errorlabel.config(bg='white')
    labelExemple.pack()
    accuracylabel.pack()
    sensitivitylabel.pack()
    specificitylabel.pack()
    errorlabel.pack()
    
#segmentation des bases de donnees 
liste_A=segmentation(data_A)
liste_B=segmentation(data_B)
liste_C=segmentation(data_C)
liste_D=segmentation(data_D)
liste_E=segmentation(data_E)

#calcul des attributs 
attribut_A=list_attribut(liste_A)
attribut_B=list_attribut(liste_B)
attribut_C=list_attribut(liste_C)
attribut_D=list_attribut(liste_D)
attribut_E=list_attribut(liste_E)

#creation des matrices donnees
mattrice_A=np.asarray(attribut_A)
mattrice_B=np.asarray(attribut_B)
mattrice_C=np.asarray(attribut_C)
mattrice_D=np.asarray(attribut_D)
mattrice_E=np.asarray(attribut_E)

#Concatenation matrice donnees
AE=np.concatenate((mattrice_A,mattrice_E))
BE=np.concatenate((mattrice_B,mattrice_E))
CE=np.concatenate((mattrice_C,mattrice_E))
DE=np.concatenate((mattrice_D,mattrice_E))

#Creation des label
label_ABCD=np.zeros(409,dtype=int)
label_E=np.ones(409,dtype=int)

#Concatenation matrice label
label_ABCDE=np.concatenate((label_ABCD,label_E))
#classification svm
accuracy_svm_AE,sensitivity_svm_AE,specificity_svm_AE,erreur_svm_AE=Classification_svm(AE, label_ABCDE)
accuracy_svm_BE,sensitivity_svm_BE,specificity_svm_BE,erreur_svm_BE=Classification_svm(BE, label_ABCDE)
accuracy_svm_CE,sensitivity_svm_CE,specificity_svm_CE,erreur_svm_CE=Classification_svm(CE, label_ABCDE)
accuracy_svm_DE,sensitivity_svm_DE,specificity_svm_DE,erreur_svm_DE=Classification_svm(DE, label_ABCDE)

#classification kmeans 
accuracy_kmeans_AE,sensitivity_kmeans_AE,specificity_kmeans_AE,erreur_kmeans_AE=classification_kmeans(AE, label_ABCDE)

accuracy_kmeans_BE,sensitivity_kmeans_BE,specificity_kmeans_BE,erreur_kmeans_BE=classification_kmeans(BE, label_ABCDE)
accuracy_kmeans_CE,sensitivity_kmeans_CE,specificity_kmeans_CE,erreur_kmeans_CE=classification_kmeans(CE, label_ABCDE)
accuracy_kmeans_DE,sensitivity_kmeans_DE,specificity_kmeans_DE,erreur_kmeans_DE=classification_kmeans(DE, label_ABCDE)

#interface graphique 
root=Tk()
root.config(background='white')
s = ttk.Style()
s.configure('TFrame', background='white')
frm = ttk.Frame(root, style='Frame1.TFrame',padding=100)
frm.grid()


ttk.Label(frm, text="DETECTION DE CRISE EPILEPTIQUE " , background='white').grid(column=0, row=0, sticky="n")


ttk.Label(frm, text="Affichage des signaux EEG" ,background='white').grid(column=0, row=3)
ttk.Button(frm, text="Afficher", command=affiche).grid(column=1, row=3)

ttk.Label(frm, text="Effectuer la Classification  ",background='white').grid(column=0, row=4)
ttk.Button(frm, text="Classifier", command=resultat).grid(column=1, row=4)



root.mainloop()