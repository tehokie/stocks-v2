import numpy as np
import tensorflow as tf
from collections import deque
import random
from pykrx import stock

# --- 1. 데이터 준비 ---
# pykrx 라이브러리를 사용해 주식 데이터를 불러온다.
print("오성첨단소재(052420)의 주식 데이터를 불러옵니다...")
# get_market_ohlcv_by_date 함수로 특정 종목의 일봉 데이터를 가져온다. (OHLCV: 시가, 고가, 저가, 종가, 거래량)
df = stock.get_market_ohlcv_by_date(fromdate="20200101", todate="20231231", ticker="052420")
# 이 예제에서는 학습을 간단하게 하기 위해 '종가' 데이터만 사용한다.
price_data = df['종가'].values
print("데이터 로딩 완료!")

# --- 2. 주식 거래 환경(Stock Environment) 정의 ---
# 강화학습 에이전트가 상호작용하며 학습할 가상의 주식 거래 환경.
# CartPole 환경을 직접 만든다고 생각하면 쉽다.
class StockEnv:
    # 객체 생성 시 초기 설정을 담당하는 함수
    def __init__(self, data, initial_balance=1000000):
        self.data = data  # 학습할 주식 데이터 (종가 리스트)
        self.initial_balance = initial_balance  # 초기 자본금 (기본값: 100만원)
        self.data_len = len(data)  # 전체 데이터의 길이
        self.window_size = 10  # 에이전트가 한 번에 볼 데이터의 수 (과거 10일치 주가)

        # 행동 공간 정의: [0: 유지, 1: 매수, 2: 매도] 3가지 행동
        self.action_space = 3
        # 상태 공간 정의: 에이전트가 관찰할 정보. 과거 10일치 가격 + 현재 보유 주식 수 + 현재 잔고
        self.state_size = self.window_size + 2

    # 한 에피소드가 끝나고, 새로운 에피소드를 시작할 때 환경을 초기화하는 함수
    def reset(self):
        self.current_step = self.window_size  # 현재 시점을 첫 10일 이후로 설정 (window_size 때문)
        self.balance = self.initial_balance    # 잔고를 초기 자본금으로 리셋
        self.shares_held = 0                   # 보유 주식 수를 0으로 리셋
        self.net_worth = self.initial_balance  # 순자산(현금+주식가치)을 초기 자본금으로 리셋
        return self._next_observation()        # 첫 번째 관측값(상태)을 반환

    # 현재 시점에서 에이전트가 관찰할 상태를 생성하는 내부 함수
    def _next_observation(self):
        # 현재 스텝을 기준으로 과거 window_size 만큼의 데이터를 잘라낸다.
        frame = self.data[self.current_step - self.window_size : self.current_step]
        # 잘라낸 주가 데이터에 보유 주식 수와 잔고를 추가하여 상태를 완성한다.
        obs = np.append(frame, [self.shares_held, self.balance])
        return obs

    # 에이전트가 선택한 행동을 환경에 실행하고, 그 결과를 반환하는 함수
    def step(self, action):
        current_price = self.data[self.current_step] # 현재 시점의 가격
        
        # 행동 실행
        if action == 1:  # 매수: 현재 가진 돈으로 주식을 1주 산다.
            if self.balance > current_price:
                self.shares_held += 1
                self.balance -= current_price
        elif action == 2:  # 매도: 가지고 있는 주식을 1주 판다.
            if self.shares_held > 0:
                self.shares_held -= 1
                self.balance += current_price
        # action == 0 (유지)일 경우 아무것도 하지 않는다.
        
        # 시간 흐름: 다음 날로 이동
        self.current_step += 1
        
        # 보상 계산: 행동의 결과로 순자산이 얼마나 변했는지를 보상으로 준다.
        prev_net_worth = self.net_worth # 행동 전 순자산
        self.net_worth = self.balance + self.shares_held * current_price # 행동 후 순자산
        reward = self.net_worth - prev_net_worth # 순자산의 변화량이 보상
        
        # 종료 조건: 가지고 있는 데이터의 끝까지 도달하면 에피소드 종료
        done = self.current_step >= self.data_len -1

        return self._next_observation(), reward, done

# --- 3. DQN 에이전트 정의 ---
# DQN 알고리즘을 수행하는 에이전트
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size    # 상태의 크기 (12)
        self.action_size = action_size  # 행동의 개수 (3)
        self.memory = deque(maxlen=2000) # 경험 리플레이를 위한 메모리 (deque 사용)
        self.gamma = 0.95    # 감가율: 미래 보상의 가치를 얼마나 할인할지
        self.epsilon = 1.0  # 탐험률(Epsilon): 처음에는 100% 무작위 행동으로 시작
        self.epsilon_min = 0.01 # 탐험률의 최솟값
        self.epsilon_decay = 0.995 # 탐험률 감소 비율
        self.learning_rate = 0.001 # 학습률
        self.model = self._build_model() # Q-가치를 예측할 신경망 모델

    # Q-네트워크(신경망 모델)를 생성하는 함수
    def _build_model(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.state_size,)), # 입력층: 상태
            tf.keras.layers.Dense(24, activation='relu'),    # 은닉층 1
            tf.keras.layers.Dense(24, activation='relu'),    # 은닉층 2
            tf.keras.layers.Dense(self.action_size, activation='linear') # 출력층: 각 행동에 대한 Q값
        ])
        # 손실 함수(mse)와 옵티마이저(Adam)를 설정하여 모델을 컴파일한다.
        model.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate))
        return model

    # 에이전트의 경험(state, action, reward, next_state, done)을 메모리에 저장
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # 입실론-탐욕(epsilon-greedy) 정책에 따라 행동을 선택
    def act(self, state):
        # epsilon 확률로 무작위 행동을 선택 (탐험)
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        # 그 외의 경우에는 모델이 예측한 Q값이 가장 높은 행동을 선택 (활용)
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    # 메모리에서 미니배치를 무작위로 추출하여 모델을 학습 (경험 리플레이)
    def replay(self, batch_size):
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            # 목표(Target) Q값 계산
            target = reward # 게임이 끝났을 경우, 보상이 곧 목표값
            if not done:
                # 끝나지 않았다면, 목표값 = 현재 보상 + 감가율 * (다음 상태에서 얻을 수 있는 최대 Q값)
                target = (reward + self.gamma * np.amax(self.model.predict(next_state, verbose=0)[0]))
            
            # 학습: 모델이 현재 상태(state)에 대해 예측한 Q값(target_f)을 구한다.
            target_f = self.model.predict(state, verbose=0)
            # 그리고 우리가 선택했던 행동(action)에 대한 Q값만 실제 목표(target)값으로 갱신한다.
            target_f[0][action] = target
            # 이렇게 수정된 target_f를 정답으로 삼아 모델을 학습시킨다.
            self.model.fit(state, target_f, epochs=1, verbose=0)
            
        # 에피소드가 진행될수록 탐험률(epsilon)을 점차 줄인다.
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# --- 4. 학습 실행 ---
if __name__ == "__main__":
    # 환경과 에이전트를 생성
    env = StockEnv(price_data)
    agent = DQNAgent(env.state_size, env.action_space)
    episodes = 100      # 총 학습할 에피소드 수
    batch_size = 32     # 한 번에 학습할 데이터의 수

    # 정해진 에피소드 수만큼 학습을 반복
    for e in range(episodes):
        state = env.reset() # 환경 초기화
        state = np.reshape(state, [1, agent.state_size]) # 모델에 입력하기 위해 형태 변경
        
        # 한 에피소드는 데이터의 처음부터 끝까지 진행된다.
        for time in range(env.data_len):
            action = agent.act(state) # 행동 선택
            next_state, reward, done = env.step(action) # 행동 실행 및 결과 받기
            next_state = np.reshape(next_state, [1, agent.state_size]) # 형태 변경
            agent.remember(state, action, reward, next_state, done) # 경험 저장
            state = next_state # 상태 업데이트
            
            # 에피소드가 끝났다면 루프 종료
            if done:
                print(f"에피소드: {e+1}/{episodes}, 최종 순자산: {env.net_worth:.0f}, Epsilon: {agent.epsilon:.2f}")
                break
        
        # 메모리에 충분한 데이터가 쌓이면, 미니배치 학습을 수행
        if len(agent.memory) > batch_size:
            agent.replay(batch_size)

    # --- 5. 학습된 모델 저장 ---
    agent.model.save("stock_rl_model.h5")
    print("학습된 모델을 stock_rl_model.h5 파일로 저장했습니다.")