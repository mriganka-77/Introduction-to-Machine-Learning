
# - [ ] Implement simple linear regression using gradient descent to estimate the slope and intercept. Use a learning rate of 0.01 and run for 1000 iteration

import random

def generate_data(m, c, num_points=100, noise_factor=2):
    """Generates synthetic data points (x, y) based on y = mx + c with noise."""
    data = []
    for i in range(num_points):
        x = i / 10.0  # Scale x to avoid exploding gradients with large inputs if not normalized, though simple GD should handle small range
        noise = random.uniform(-noise_factor, noise_factor)
        y = m * x + c + noise
        data.append((x, y))
    return data

def mean_squared_error(m, c, data):
    """Calculates Mean Squared Error."""
    total_error = 0
    n = len(data)
    for x, y in data:
        prediction = m * x + c
        total_error += (prediction - y) ** 2
    return total_error / n

def gradient_descent(data, learning_rate=0.01, epochs=1000):
    """Performs gradient descent to estimate m and c."""
    m = 0.0
    c = 0.0
    n = len(data)
    
    print(f"Starting Gradient Descent: lr={learning_rate}, epochs={epochs}")
    
    for epoch in range(epochs):
        m_grad = 0
        c_grad = 0
        
        for x, y in data:
            prediction = m * x + c
            error = prediction - y
            m_grad += error * x
            c_grad += error
            
        m_grad = (2/n) * m_grad
        c_grad = (2/n) * c_grad
        
        m = m - learning_rate * m_grad
        c = c - learning_rate * c_grad
        
        if epoch % 100 == 0:
            loss = mean_squared_error(m, c, data)
            print(f"Epoch {epoch}: Cost={loss:.4f}, m={m:.4f}, c={c:.4f}")
            
    return m, c

def main():
    # True parameters
    TRUE_M = 3.0
    TRUE_C = 5.0
    
    print(f"True Relation: y = {TRUE_M}x + {TRUE_C}")
    
    # Generate data
    data = generate_data(TRUE_M, TRUE_C, num_points=50)
    
    # Run Gradient Descent
    estimated_m, estimated_c = gradient_descent(data, learning_rate=0.01, epochs=1000)
    
    print("\nEstimation Complete:")
    print(f"Estimated m: {estimated_m:.4f}")
    print(f"Estimated c: {estimated_c:.4f}")

if __name__ == "__main__":
    main()
