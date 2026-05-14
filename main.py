import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime



MONTHS = [ "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec" ]


def load_minesweeper_data(path):
    stats = []
    dayMin = None
    dayMax = None
    timeMin = None
    timeMax = None

    with open(path, "r") as f:
        text = f.read()

        lines = text.splitlines()

        stat = {}

        for i, line in enumerate(lines):
            words = line.split(" ")

            if words[1] not in MONTHS:
                print("ERROR MONTH", line, i)

            dayIndex = datetime.strptime(words[0] + " " + words[1] + " " + " 2026", "%d %b %Y").timetuple().tm_yday
            time = (int(words[2]) * 60) + (int(words[3]) * 1)

            if dayMin == None or dayIndex < dayMin:
                dayMin = dayIndex

            if dayMax == None or dayIndex > dayMax:
                dayMax = dayIndex

            if timeMin == None or time < timeMin:
                timeMin = time

            if timeMax == None or time > timeMax:
                timeMax = time

            stat["dayIndex"] = dayIndex
            stat["time"] = time

            stats.append(stat.copy())

    return stats, dayMin, dayMax, timeMin, timeMax


def main():

    def normalize_day(d, lo, hi):
        return (d - lo) / (hi - lo)

    def normalize_time(t, lo, hi):
        return (t - lo) / (hi - lo)

    def unnormalize_time(nt, lo, hi):
        return (nt * (hi - lo)) + lo

    stats, dayMin, dayMax, timeMin, timeMax = load_minesweeper_data("minesweeper.txt")

    statsRaw = np.zeros((len(stats), 2))
    nn_data_i = np.zeros((len(stats), 1))
    nn_data_o = np.zeros((len(stats), 1))
    index = 0
    for s in stats:
        dayIndex_norm = normalize_day(s["dayIndex"], dayMin, dayMax)
        time_norm = normalize_time(s["time"], 0, timeMax) # NOTE: we dont really want to limit time from bottom

        statsRaw[index] = (s["dayIndex"], s["time"])
        nn_data_i[index] = dayIndex_norm
        nn_data_o[index] = time_norm
        index += 1



    nn_data_i = torch.tensor(nn_data_i, dtype=torch.float32)
    nn_data_o = torch.tensor(nn_data_o, dtype=torch.float32)

    model = nn.Sequential(nn.Linear(1, 20), nn.ReLU(), nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 1))
    # model = nn.Sequential(nn.Linear(1, 2), nn.ReLU(), nn.Linear(2, 1))
    # model = nn.Sequential(nn.Linear(1, 20), nn.ReLU(), nn.Linear(20, 1))
    # model = nn.Sequential(nn.Linear(1, 10), nn.ReLU(), nn.Linear(10, 10), nn.ReLU(), nn.Linear(10, 1))

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(5000):
        outputs = model(nn_data_i)
        loss = criterion(outputs, nn_data_o)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            print(f"epoch {epoch}, loss: {loss.item()}")




    DAYS_PREDICT = 100
    statsPredicted = np.zeros(DAYS_PREDICT)
    nn_gen_input = np.arange(0, dayMax + 1 + DAYS_PREDICT, 1, dtype=np.float32).reshape(-1, 1) 

    with torch.no_grad():
        statsPredicted = unnormalize_time(model(torch.from_numpy(normalize_day(nn_gen_input, dayMin, dayMax))).numpy(), 0, timeMax)




    plt.figure(figsize=(6, 6))

    plt.scatter(statsRaw[:, 0], statsRaw[:, 1])
    plt.scatter(nn_gen_input[:, 0], statsPredicted[:, 0])

    plt.title("nn results")
    plt.xlabel("day")
    plt.ylabel("game time")
    plt.legend()
    plt.grid(True)

    plt.show()

main()
