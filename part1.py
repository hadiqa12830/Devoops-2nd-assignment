# Import numpy for numerical operations and arrays
import numpy as np
# Import pandas to read CSV file into a DataFrame
import pandas as pd
# Import matplotlib for plotting graphs (loss curves and regression line)
import matplotlib.pyplot as plt
# Print an opening message 
print("Part 1: Univariate Linear Regression (GRE -> Chance of Admit)")

#  Step 1: Load the dataset
# Read the CSV file named 'Admission_Predict_Ver1.1.csv' 
data = pd.read_csv("Admission_Predict_Ver1.1.csv")

# Print the first five rows to visually confirm the dataset loaded correctly
print("Preview of the loaded dataset (first 5 rows):")
print(data.head())

# Step 2: Identify required columns
# The dataset contains many columns; we require GRE Score and Chance of Admit columns.
# I attempt to use the expected column names directly.
# 'GRE Score' typically stores the GRE values.
# 'Chance of Admit ' (note trailing space) typically stores the chance values.
# I fetch them into numpy arrays for faster numeric operations.
X_raw = data["GRE Score"].values           # raw GRE scores as numpy array
y_raw = data["Chance of Admit "].values    # raw chance of admit as numpy array

# Step 3: Target preprocessing 
# Some dataset variants provide chance as percentage (0-100).I convert to fractional (0-1) if needed.
# Check maximum value: if > 1.5, assume it's in percent and divide by 100.
if np.max(y_raw) > 1.5:
    # Convert percent to fraction (0-1)
    y = y_raw / 100.0
else:
    # Already in 0-1 range, copy to avoid modifying original array
    y = y_raw.copy()

# Step 4: Feature normalization 
# Normalization (standardization) helps gradient descent converge: x_norm = (x - mean)/std
# Compute mean and standard deviation of GRE scores
mean_X = np.mean(X_raw)    # mean GRE score
std_X = np.std(X_raw)      # standard deviation of GRE scores

# if std is zero, raising an error because normalization would divide by zero
if std_X == 0:
    raise ValueError("Standard deviation of GRE scores is zero; cannot normalize.")

# Apply normalization to create X (normalized GRE)
X = (X_raw - mean_X) / std_X

# Step 5: Define the prediction (hypothesis) function 
# The linear model: h(x) = theta0 + theta1 * x
# This function accepts a numpy array of x values and theta parameters and returns predictions.
def predict(x_array, theta0, theta1):
    ## The text inside triple quotes is a docstring, used to describe what the function does.
    """
    Predict function for univariate linear regression.
    x_array : numpy array of shape (n,) with normalized GRE scores
    theta0  : intercept (float)
    theta1  : slope coefficient (float)
    returns : numpy array of shape (n,) containing predictions
    """
    # Ensure x_array is a numpy array and flattened to 1D
    x = np.array(x_array).reshape(-1)
    # Compute linear predictions elementwise and return
    return theta0 + theta1 * x

#  Step 6: Define Mean Squared Error function 
# MSE = (1/n) * sum((y_pred - y_true)^2)
def mean_squared_error(y_true, y_pred):
    """
    Compute Mean Squared Error between true labels and predictions.
    y_true: numpy array of true target values
    y_pred: numpy array of predicted values
    returns: float (MSE)
    """
    # Convert inputs to numpy arrays flattened to 1D
    y_t = np.array(y_true).reshape(-1)
    y_p = np.array(y_pred).reshape(-1)
    # Compute squared errors and return their mean
    return np.mean((y_p - y_t) ** 2)

# Step 7: Implement batch gradient descent
def batch_gradient_descent(x, y, alpha, epochs, theta0_init=0.0, theta1_init=0.0, verbose=False):
    """
    Run batch gradient descent to learn theta0 and theta1.
    x           : numpy array of normalized features (n,)
    y           : numpy array of targets (n,)
    alpha       : learning rate (float)
    epochs      : number of iterations (int)
    theta0_init : initial theta0 value (float)
    theta1_init : initial theta1 value (float)
    verbose     : if True, print progress periodically
    returns     : (theta0, theta1, loss_history) where loss_history is list of MSE per epoch
    """
    # Number of training samples
    n = len(y)
    # Initialize parameters with provided initial values
    theta0 = float(theta0_init)
    theta1 = float(theta1_init)
    # Prepare list to record loss at each epoch
    loss_history = []
    # Main loop: perform updates for the specified number of epochs
    for epoch in range(epochs):
        # Compute predictions for current parameters on all training samples
        y_pred = predict(x, theta0, theta1)

        # Compute error vector (prediction - actual)
        error = y_pred - y

        # Compute gradients (partial derivatives of MSE)
        # d/dtheta0 = (2/n) * sum(error)
        # d/dtheta1 = (2/n) * sum(error * x)
        grad_theta0 = (2.0 / n) * np.sum(error)
        grad_theta1 = (2.0 / n) * np.sum(error * x)

        # Update parameters in direction of negative gradient scaled by learning rate alpha
        theta0 = theta0 - alpha * grad_theta0
        theta1 = theta1 - alpha * grad_theta1

        # Compute current loss after update and append to history
        current_loss = mean_squared_error(y, predict(x, theta0, theta1))
        loss_history.append(current_loss)

        # If verbose, print progress at intervals to monitor training
        if verbose:
            # Print every 50 epochs and also the first and last epoch for information
            if (epoch == 0) or ((epoch + 1) % 50 == 0) or (epoch + 1 == epochs):
                print(f"Epoch {epoch+1}/{epochs} — loss: {current_loss:.6f} — theta0: {theta0:.6f}, theta1: {theta1:.6f}")

    # Return learned parameters and training loss history
    return theta0, theta1, loss_history

#  Step 8: Try multiple learning rates and collect loss curves 
# Define candidate learning rates (alphas) that we want to compare
alpha_candidates = [0.001, 0.01, 0.05, 0.1]

# Define number of epochs to train for each candidate (same for all to compare)
num_epochs = 300

# Dictionary to store loss history for each alpha tried
loss_histories = {}

# Loop over each learning rate to train a model and store its loss curve
for alpha in alpha_candidates:
    # Inform user which alpha is currently training
    print(f"\nTraining with learning rate alpha = {alpha}")

    # Run batch gradient descent with verbose False to limit console output
    learned_theta0, learned_theta1, losses = batch_gradient_descent(X, y, alpha, num_epochs, verbose=False)

    # Store loss history in dictionary keyed by alpha
    loss_histories[alpha] = losses

    # Print final learned parameters and final loss for this alpha
    print(f"Alpha {alpha} finished. Final theta0 = {learned_theta0:.6f}, theta1 = {learned_theta1:.6f}")
    print(f"Final training MSE for alpha {alpha}: {losses[-1]:.6f}")

# Step 9: Plot training loss vs epochs for each alpha
# Create a new figure for the loss curves
plt.figure(figsize=(9, 6))
# For each alpha, plot its recorded loss history across epochs
for alpha, losses in loss_histories.items():
    # Plot the list of loss values with epoch index on x-axis
    plt.plot(range(1, len(losses) + 1), losses, label=f"alpha = {alpha}")

# Label the axes and title the plot
plt.xlabel("Epochs")                             # x-axis label
plt.ylabel("Training Loss (MSE)")                # y-axis label
plt.title("Std1: Training Loss vs Epochs for different learning rates")  # plot title

# Show legend to identify which line corresponds to which alpha
plt.legend()

# Add grid lines to aid visual reading
plt.grid(True)

# Adjust layout and display the plot window
plt.tight_layout()
plt.show()

# Step 10: Choose best alpha and epochs 
# Based on the plotted curves we manually pick best hyperparameters.
# For Std 1 we choose alpha = 0.05 and use full epochs = 300 for final training.
best_alpha = 0.05       # chosen learning rate
best_epochs = 300       # chosen number of epochs

print(f"\nChosen hyperparameters for final model (Std1): alpha = {best_alpha}, epochs = {best_epochs}")

# Step 11: Retrain final model on full training data 
# Train with chosen hyperparameters and verbose True to show progress
final_theta0, final_theta1, final_loss_history = batch_gradient_descent(X, y, best_alpha, best_epochs, verbose=True)

# Print final learned parameters and final training loss value
print(f"\nFinal learned parameters (Std1): theta0 = {final_theta0:.6f}, theta1 = {final_theta1:.6f}")
print(f"Final training MSE (Std1): {final_loss_history[-1]:.6f}")

# Step 12: Plot regression line against actual data
# For a clear plot we convert normalized x back to original GRE scale for the x-axis labels.
# Create a smooth range of normalized x values spanning the data range
x_norm_line = np.linspace(np.min(X), np.max(X), 200)   # 200 points in normalized space

# Convert these normalized x values back to original GRE scores using mean and std
x_orig_line = x_norm_line * std_X + mean_X

# Compute predicted y values for the smooth normalized x range using learned theta
y_line = predict(x_norm_line, final_theta0, final_theta1)

# Plot the original data points (GRE original vs target) as scatter
plt.figure(figsize=(9, 6))
plt.scatter(X_raw, y, s=25, alpha=0.7, label="Actual data points")

# Plot the learned regression line (on original GRE scale)
plt.plot(x_orig_line, y_line, color="red", linewidth=2, label="Learned regression line")

# Label axes and title
plt.xlabel("GRE Score (original scale)")
plt.ylabel("Chance of Admit (0-1)")
plt.title("Std1: GRE Score vs Chance of Admit with learned regression line")

# Show legend and grid for readability
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 13: Compute and print Pearson correlation 
# Pearson correlation gives a single number describing linear association between GRE and Chance
corr_matrix = np.corrcoef(X_raw, y)   # 2x2 correlation matrix
pearson_corr = corr_matrix[0, 1]      # off-diagonal element is the correlation between X and y

# Show the computed correlation to the user
print(f"Pearson correlation between GRE and Chance : {pearson_corr:.4f}")

# Provide a short interpretation based on correlation magnitude
if abs(pearson_corr) >= 0.7:
    print("Interpretation: Strong linear relationship between GRE and admission chance.")
elif abs(pearson_corr) >= 0.3:
    print("Interpretation: Moderate linear relationship; GRE influences admission chance but is not the only factor.")
else:
    print("Interpretation: Weak linear relationship; GRE alone is not a strong predictor of admission chance.")

