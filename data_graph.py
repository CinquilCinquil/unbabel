import matplotlib.pyplot as plt

# Define the data points
x = None
y = None
with open('data_file2.txt', 'r') as file:
    y = [float(line) for line in file.readlines()]
x = [i for i in range(len(y))]

# Create the line plot
plt.plot(x, y)
plt.plot(x, [6] * len(x))
plt.plot(x, [7] * len(x))
plt.plot(x, [8] * len(x))

# Add labels and title
plt.xlabel('X-axis')
plt.ylabel('Y-axis')

# Display the plot
plt.show()