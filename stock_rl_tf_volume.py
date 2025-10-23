import numpy as np
import tensorflow as tf
from collections import deque
import random
from pykrx import stock
from sklearn.preprocessing import MinMaxScaler

# --- 1. 데이터 준비 및 전처리 ---
# pykrx 라이브러리를 사용해 주식 데이터를 불러온다.
print("오성첨단소재(052420)의 주식 데이터를 불러옵니다...")
df = stock.get_market_ohlcv_by_date(fromdate="20200101", todate="20231231", ticker="052420")

# 데이터 정규화: 가격과 거래량의 스케일이 다르므로 0~1 사이의 값으로 정규화한다.
scaler_price = MinMaxScaler()
scaler_volume = MinMaxScaler()

# 이 예제에서는 '종가'와 '거래량' 데이터를 사용한다.
price_data = scaler_price.fit_transform(df[['종가']]).flatten()
volume_data = scaler_volume.fit_transform(df[['거래량']]).flatten()
print("데이터 로딩 및 정규화 완료!")


# --- 2. 주식 거래 환경(Stock Environment) 정의 ---
class StockEnv:
    def __init__(self, price_data, volume_data, initial_balance=1000000):
        self.price_data = price_data
        self.volume_data = volume_data
        self.initial_balance = initial_balance
        self.data_len = len(price_data)
        self.window_size = 10

        self.action_space = 3
        # 상태 공간 정의: 과거 10일치 가격 + 과거 10일치 거래량 + 보유 주식 수 + 잔고
        self.state_size = self.window_size * 2 + 2

    def reset(self):
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        return self._next_observation()

    def _next_observation(self):
        # 현재 스텝 기준, 과거 window_size 만큼의 가격과 거래량 데이터를 잘라낸다.
        price_frame = self.price_data[self.current_step - self.window_size : self.current_step]
        volume_frame = self.volume_data[self.current_step - self.window_size : self.current_step]
        
        # 가격, 거래량 데이터에 보유 주식 수와 잔고를 추가하여 상태를 완성한다.
        obs = np.concatenate((price_frame, volume_frame, [self.shares_held, self.balance]))
        return obs

    def step(self, action):
        # 실제 거래 가격은 정규화되지 않은 원본 가격을 사용해야 한다.
        # 하지만 이 예제에서는 편의상 정규화된 가격으로 계산을 근사한다.
        # (개선점: 정규화 되돌리는 로직 추가 필요)
        current_price = self.price_data[self.current_step]
        
        if action == 1:  # 매수
            if self.balance > current_price:
                self.shares_held += 1
                self.balance -= current_price
        elif action == 2:  # 매도
            if self.shares_held > 0:
                self.shares_held -= 1
                self.balance += current_price
        
        self.current_step += 1
        
        prev_net_worth = self.net_worth
        self.net_worth = self.balance + self.shares_held * current_price
        reward = self.net_worth - prev_net_worth
        
        done = self.current_step >= self.data_len - 1

        return self._next_observation(), reward, done

# --- 3. DQN 에이전트 정의 ---
# (이전 코드와 동일, state_size가 달라져도 자동으로 적용되므로 수정 필요 없음)
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = self._build_model()

    def _build_model(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.state_size,)),
            tf.keras.layers.Dense(24, activation='relu'),
            tf.keras.layers.Dense(24, activation='relu'),
            tf.keras.layers.Dense(self.action_size, activation='linear')
        ])
        model.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate))
        return model

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                target = (reward + self.gamma * np.amax(self.model.predict(next_state, verbose=0)[0]))
            
            target_f = self.model.predict(state, verbose=0)
            target_f[0][action] = target
            self.model.fit(state, target_f, epochs=1, verbose=0)
            
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# --- 4. 학습 실행 ---
if __name__ == "__main__":
    # 환경과 에이전트를 생성
    env = StockEnv(price_data, volume_data)
    agent = DQNAgent(env.state_size, env.action_space)
    episodes = 100
    batch_size = 32

    for e in range(episodes):
        state = env.reset()
        state = np.reshape(state, [1, agent.state_size])
        
        for time in range(env.data_len):
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            next_state = np.reshape(next_state, [1, agent.state_size])
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            
            if done:
                print(f"에피소드: {e+1}/{episodes}, 최종 순자산: {env.net_worth:.2f}, Epsilon: {agent.epsilon:.2f}")
                break
        
        if len(agent.memory) > batch_size:
            agent.replay(batch_size)

    # --- 5. 학습된 모델 저장 ---
    agent.model.save("stock_rl_volume_model.h5")
    print("학습된 모델을 stock_rl_volume_model.h5 파일로 저장했습니다.")
