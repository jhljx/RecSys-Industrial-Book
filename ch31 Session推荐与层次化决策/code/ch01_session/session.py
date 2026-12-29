"""[MOCK] One ordered event stream per user; timestamps in seconds."""


def sessions(events, timeout=1800):
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    episode = []
    for time, action, reward in events:
        if episode and time < previous:
            raise ValueError("out of order")
        if episode and time - previous >= timeout:
            yield episode
            episode = []
        episode.append((time, action, reward))
        previous = time
    if episode:
        yield episode


def blocks(episode, period=2, gamma=0.9):
    if period <= 0:
        raise ValueError("period must be positive")
    history = []
    for i in range(0, len(episode), period):
        batch = episode[i : i + period]
        state = tuple(history)
        gain = sum(gamma**k * e[2] for k, e in enumerate(batch))
        history.extend(batch)
        yield state, gain, 0 if len(history) == len(episode) else gamma ** len(batch)


if __name__ == "__main__":
    data = [(0, [1], 1), (10, [2, 3], -1), (15, [4], 2), (1815, [5], 0)]
    result = [list(blocks(ep)) for ep in sessions(data)]
    assert len(result) == 2 and result[0][0][2] == 0.9**2
    assert result[1][0] == ((), 0, 0)
    print(result)
