#Question : - [ ] Implement gradient descent algorithm for simple linear regression to find optimal m and c values. This involves 
#1. Initialising m and c 
#2. iteratively cost function with respect to m and c and specify learning rate 
#3. Running the iteration for a fix number of EPOCS

#Kindly note the above program need to be implemented without any inbuilt function.



import random

def generate_data(optimal_m, optimal_c, num_points=100, noise_factor=10):
    """
    Generates synthetic data points (x, y) based on y = mx + c with some random noise.
    """
    data_points = []
    for i in range(num_points):
        x = i  # Let x be 0, 1, 2, ...
        # Add some randomness to y
        noise = random.uniform(-noise_factor, noise_factor)
        y = optimal_m * x + optimal_c + noise
        data_points.append((x, y))
    return data_points
def mean_squared_error(m, c, data_points):
    """
    Calculates the Mean Squared Error (MSE) cost function.
    Cost = (1/n) * sum((y_pred - y_actual)^2)
    """
    total_error = 0
    n = len(data_points)
    for x, y in data_points:
        prediction = m * x + c
        total_error += (prediction - y) ** 2
    return total_error / n

def gradient_descent(data_points, learning_rate=0.0001, epochs=1000):
    """
    Performs gradient descent to find optimal m and c.
    """
    # 1. Initialising m and c
    m = 0
    c = 0
    n = len(data_points)

    print(f"Starting Gradient Descent with learning_rate={learning_rate}, epochs={epochs}")
    print(f"Initial m={m}, c={c}")

    for epoch in range(epochs):
        # 2. Iteratively calculate gradients
        m_gradient = 0
        c_gradient = 0
        
        # Calculate gradients sum
        for x, y in data_points:
            prediction = m * x + c
            # Derivatives of MSE with respect to m and c:
            # d(Cost)/dm = (2/n) * sum((prediction - y) * x)
            # d(Cost)/dc = (2/n) * sum(prediction - y)
            m_gradient += (prediction - y) * x
            c_gradient += (prediction - y)
        
        # Average the gradients
        m_gradient = (2/n) * m_gradient
        c_gradient = (2/n) * c_gradient

        # Update m and c
        m = m - learning_rate * m_gradient
        c = c - learning_rate * c_gradient

        # Print progress every 100 epochs
        if epoch % 100 == 0:
            current_cost = mean_squared_error(m, c, data_points)
            print(f"Epoch {epoch}: Cost={current_cost:.4f}, m={m:.4f}, c={c:.4f}")

    return m, c

def main():
    # True values we want to find
    TRUE_M = 3
    TRUE_C = 5
    
    print(f"Generating data with True m={TRUE_M}, True c={TRUE_C}")
    data = generate_data(TRUE_M, TRUE_C, num_points=50, noise_factor=5)
    
    # 3. Running the iteration for a fix number of EPOCS
    final_m, final_c = gradient_descent(data, learning_rate=0.0001, epochs=20000)
    
    print("\nTraining Complete!")
    print(f"Final m: {final_m:.4f} (True: {TRUE_M})")
    print(f"Final c: {final_c:.4f} (True: {TRUE_C})")

if __name__ == "__main__":
    main()
