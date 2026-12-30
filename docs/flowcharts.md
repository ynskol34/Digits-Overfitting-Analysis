
# Project Flowchart

This flowchart illustrates the execution steps of the Digits Overfitting Analysis project.

```mermaid
flowchart TD
    A([Start]) --> B[Load Digits Dataset]
    B --> C[Display Dataset Information]
    C --> D[Visualize Sample Images]
    D --> E[Split Dataset into Training and Test Sets]
    
    E --> F[Decision Tree Experiment]
    F --> G[Train Models with max_depth 1-20]
    G --> H[Calculate Training and Test Accuracy]
    H --> I[Save Decision Tree Results]
    I --> J[Plot Decision Tree Results]
    J --> K[Evaluate Best Decision Tree Model]
    
    K --> L[Random Forest Experiment]
    L --> M[Train Models with Different n_estimators]
    M --> N[Calculate Training and Test Accuracy]
    N --> O[Save Random Forest Results]
    O --> P[Plot Random Forest Results]
    
    P --> Q[Compare Decision Tree and Random Forest]
    Q --> R[Save Model Comparison Results]
    R --> S([End])
```
