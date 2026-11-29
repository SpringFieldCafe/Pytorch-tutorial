import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
import torch.nn.functional as F

BATCH_SIZE=32
LR=0.01
EPSILON=0.9
GAMMA=0.9
TARGET_REPLACE_ITER=100
MEMORY_CAPACITY=2000
env=gym.make('CartPole-v1',render_mode='human')
env=env.unwrapped
N_ACTIONS=env.action_space.n
N_STATES=env.observation_space.shape[0]

class Net(nn.Module):
    def __init__(self,):
        super(Net,self,).__init__()
        # self.fc1=nn.Linear(N_STATES,10)
        # self.fc1.weight.data.normal(0,0.1)
        # self.out=nn.Linear(10,N_ACTIONS)
        # self.out.weight.data.normal(0,0.1)
        self.layers=nn.Sequential(
            nn.Linear(N_STATES,10),
            nn.ReLU(),
            nn.Linear(10,N_ACTIONS,),
        )
        nn.init.normal_(self.layers[0].weight,mean=0.0,std=0.1)
        nn.init.normal_(self.layers[2].weight,mean=0.0,std=0.1)

    def forward(self,x):
        # x=self.fc1(x)
        # x=F.relu(x)
        # actions_value=self.out(x)
        # return actions_value
        return self.layers(x)


class DQN(object):
    def __init__(self):
        self.eval_net,self.target_net=Net(),Net()

        self.learn_step_counter=0
        self.memory_counter=0
        self.memory=np.zeros((MEMORY_CAPACITY,N_STATES*2+2))
        self.optimizer=torch.optim.Adam(self.eval_net.parameters(),lr=LR)
        self.loss_func=nn.MSELoss()

    def choose_action(self,x):
        x=torch.unsqueeze(torch.FloatTensor(x),0)
        if np.random.uniform()<EPSILON:
            action_value=self.eval_net.forward(x)
            action=torch.max(action_value,1)[1].data.numpy()[0]
        else:
            action=np.random.randint(0,N_ACTIONS)

        return action

    def store_transition(self,s,a,r,s_):
        transition=np.hstack((s,[a,r],s_))
        index=self.memory_counter  % MEMORY_CAPACITY
        self.memory[index,:]=transition
        self.memory_counter+=1

    def learn(self):
        if self.learn_step_counter % TARGET_REPLACE_ITER==0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        self.learn_step_counter+=1

        sample_index=np.random.choice(MEMORY_CAPACITY,BATCH_SIZE)
        b_memory=self.memory[sample_index,:]
        b_s=torch.FloatTensor(b_memory[:,:N_STATES])
        b_a=torch.as_tensor(b_memory[:,N_STATES],dtype=torch.long).unsqueeze(1)
        b_r=torch.FloatTensor(b_memory[:,N_STATES+1])
        b_s_=torch.FloatTensor(b_memory[:,-N_STATES:])

        q_eval=self.eval_net(b_s).gather(1,b_a).squeeze(1)
        q_next=self.target_net(b_s_).detach()
        q_target=b_r+GAMMA*q_next.max(1)[0]

        loss=self.loss_func(q_eval,q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def cal_rewardI(
    next_state,
    x_threshold,
    theta_threshold,
    velocity_scale=1.0,
    angular_velocity_scale=1.0        
):    #LQR思想
    x,x_dot,theta,theta_dot=next_state

    position_cost=(x/x_threshold)**2
    angle_cost=(theta/theta_threshold)**2

    velocity_cost=0.05*(x_dot/velocity_scale)**2
    angular_velocity_cost=0.05*pow((theta_dot/angular_velocity_scale),2)

    return float(0.7-position_cost-angular_velocity_cost-angle_cost-velocity_cost)


if __name__=="__main__":
    dqn=DQN()
    for i in range(400):
        s,_=env.reset()
        ep_r=0
        while True:
            env.render()
            a=dqn.choose_action(s)

            s_,_,terminated,truncated,info=env.step(a)
            done=terminated or truncated

            r=cal_rewardI(
                next_state=s_,
                x_threshold=env.x_threshold,
                theta_threshold=env.theta_threshold_radians,
            )

            
            dqn.store_transition(s,a,r,s_)

            ep_r+=r

            if dqn.memory_counter>MEMORY_CAPACITY:
                dqn.learn()
                if done:
                    print('Ep:',i,'    | Ep-r',round(ep_r,4))

            if done:
                break

            s=s_
           
            