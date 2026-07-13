# Simple Disease Prediction without ML libraries

def predict_disease(fever, cough, headache):
    
    if fever == 1 and cough == 1:
        return "Flu 🦠"
    
    elif fever == 1 and headache == 1:
        return "Viral Infection 🤒"
    
    elif fever == 0 and cough == 0 and headache == 0:
        return "Healthy 😊"
    
    else:
        return "Mild Infection 🤧"



print("Enter symptoms (1 = Yes, 0 = No)")

fever = int(input("Fever: "))
cough = int(input("Cough: "))
headache = int(input("Headache: "))


result = predict_disease(fever, cough, headache)

print("\nPredicted Result:", result)