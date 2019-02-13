DRCN [paper](https://cv.snu.ac.kr/research/DRCN/)

## 0. Abstract
- SR을 위한 새 아키텍쳐인 Deeply-recursive convolutional network (DRCN)을 소개
- 새로운 Convolution 연산을 수행하기 위해 필요한 추가적인 파라미터 없이 성능을 향상시킴.
- 기존의 Gradient Descent 방법으로는 그라디언트 베니싱/익스플로딩이 발생하여 학습이 불가능함. 
  - 2가지 추가 방법을 제안: recursive-supervision and skip-connection.

## 1. Introduction
- Image Super resolution에서 CNN의 receptive field는 맥락정보의 양을 결정
- SR문제에서 주변 픽셀 정보를 많이 수집하고 분석하는 것은 다운 샘플링 된 이미지의 단서를 많이 얻는 것
- Deep Convolutional Network에서 성공적으로 receptive field를 늘렸고 이 방법 중 하나는 network depth를 늘리는 것
- network의 depth를 늘리면서 생기는 문제
  - convolutional layer의 필터가 1*1보다 큰 경우 : parameter수가 크게 증가
  - pooling layer 사용 : pixel-wise information 손실 -> SR에서 사용안함.
  - weight layer 증가 -> more parameter -> overfitting과 모델이 비대해지는 문제
- 위의 문제들을 DRCN으로 해결
  - 1. 모든 recursion이 supervised : 모든 recursion 방법이 동일, 각각의 recursion이 다른 예측을 하는데 이를 모두 final result에 반영
  - 2. Skip-connection (VDSR과 동일) : recon net = recursive net + input

## 2. Related Work
### 2.1 Single-Image Super-Resolution
- 다양한 방법이 있지만 SRCNN이 보여준 CNN의 end-to-end 학습이 정말 대단했음
- SRCNN을 더 발전시키려고 층을 더 깊이 쌓고자 했으나 모델이 너무 커져버림(매개변수가 많아지고, 모델이 커지면 커질수록 데이터가 많이 필요하므로 오버피팅의 우려가 있음)
- 제한된 크기에서 깊은 모델을 구현하고자 함, 재귀적으로 receptive field를 확장하기 때문에 모델 크기가 늘어나지 않음 
---
### 2.2 Recursive Neural Network in Computer Vision
---
- Socher et al.이 적용을 해보았으나, 입력의 차원이 출력의 차원보다 두 배나 컸고(Dimension Reduction이 발생) recursive convolution이 단 두 번만 적용되었다. SR은 full-size 영상을 예측해야 하므로, dimension reduction은 용납될 수 없다.
- Eigen et al.은 dimension reduction을 해결했다. 하지만 overfitting에 의해 좋은 성과를 거두지 못했다. overfitting을 해결하기 위해 Liang and Hu는 모든 unfolded layers에 feed-forward input을 가진 recurrent layer를 사용했다. 결과는 좋았다.
- 본 논문이 제시하는 모델은 convolution을 사용하는 recursive와 recurrent layer로 이루어져있다는 점에서 상위 두 개의 모델과 닮아있다. 더 깊이 쌓고 같은 convolution을 수행하는데도 성능이 좋게 나온다.
---

## 3. Proposed Method
### 3.1 Basic Model
* 입력이미지는 흑백 or RGB
* 3 종류의 레이어
 1. embedding: inference로 들어갈 수 있는 맵으로 만듦-채널 확장 및 기본 특징 검출.embedding에서의 학습은 다른 종류의 레이어들과 end-to-end로 진행(ReLU) - f1
 2. inference: 재귀로 특징을 잡아냄. inference는 단일 재귀 계층(컨볼루션이 같음).(ReLU) - f2
 3. reconstruction: 이미지 재구성. 이미지를 다시 1(흑백) or 3(RGB)채널로 재구성함.(ReLU) - f3
* 3x3 필터 사용
* SRCNN처럼 타켓이미지 y를 학습함
***
### 3.2. Advanced Model

![drcn_a](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/drcn_a.JPG)

* 문제1: 재귀에서 같은 weight, bias를 쓰므로 그래디언트 폭발or소멸함
* 문제2: LR과 HR의 매우 유사한 부분들이 재귀를 거치며 사라짐

![drcn_output](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/drcn_y.JPG)

* Recursive-Supervision: 최종 출력값은 재귀 레이어의 중간 예측값들(input값 포함)의 평균.
    * 문제1 해결
    * 서로 다른 예측 손실로부터 역전파 된 모든 그라디언트를 합산하면 하나의 튀는 그라디언트의 가중치가 큰 영향을 미치지 못하므로 그라디언트 스무딩 효과가 나타함. 그라디언스 소멸/폭발 방지
    * 재귀가 너무 깊은 경우 초기 예측이 너무 높은 가중치를 받음
    * 추가 재귀를 통해 얻는 이득에 한계가 있음
* skip-connection: 재귀 레이어의 중간 예측값들(input값 포함)이 뒤를 건너 뛰고 바로 reconstruction에 입력됨
    * 문제2 해결
    * 매우 유사한 정보가 레이어를 계속 거치는 비효율성 해결
* 중간 예측 값 yd = f3(x, g(d)(f1(x)))
    * f3(x,Hd) = x + f3(Hd) 으로 동작해도 충분한 목적을 달성함

### 3.3 Training
#### Objective
- 기존의 SR은 L2 loss를 사용.
- recursive-supervisiong을 위해서는 D+1개의 목적함수를 최소화 해아함.
  - D: 각 recursion의 출력
  - 1: 최종 output

![image](https://user-images.githubusercontent.com/6357456/52694363-c5beb180-2fac-11e9-95d2-319965df03a6.png)
- 세타는 파라미터셋, y^(i)_d 는 d번째 리커젼에서의 출력이다.
- 아웃풋의 Loss는 다음과 같다.

![image](https://user-images.githubusercontent.com/6357456/52694371-d2430a00-2fac-11e9-8c69-a2b101ab4fae.png)
- 각 리커젼에서의 출력값에 웨이트를 곱한 값의 합과 최종 아웃풋간의 차이를 줄인다.

![image](https://user-images.githubusercontent.com/6357456/52694377-dbcc7200-2fac-11e9-9d97-b783aff40453.png)
- 최종적으로 파라미터를 sparse하게 만들어 주기위해 L2 regulaization을 걸어준다.
- 여기서 알파(a)는 최종결과와 중간결과간의 중요성을 나타낸다. 알파가 크면 중간결과가 중요하고, 작으면 최종결과가 중요한것이다. 
- 알파값이 커야 학습이 안정적으로 진행되며 리커젼이 쉽게 수렴한다. 
- 알파값을 학습을 하면서 줄여가면 최종결과물이 더 좋아진다.
- 베타(b)값은 가중치 감쇠 상수값이다.

- mini-batch gradient descent 방식을 사용하였다.

## 4. Experiment Result
### 4.1 training dataset
- Set5
- Set14
- B100 
- Urban100 (기존의 SR방법으로 좋은 결과를 얻지 못한 이미지들이 많음)

### 4.2 training setup
- 16번의 recursion 사용(input~output까지 20개의 convolution layer를 지나게 됨 -> embbeding *2 + inference + recursion * 16 + reconstruction)
- momentum = 0.9 , weight decay = 0.0001 , 모든 weight layer에 대해 3*3필터256개 사용
- recursive convolution의 경우 다음 계층의 같은 neural에 연결되는 경우를 제외하고는 weight를 0으로 설정
- learning rate는 초기에는 0.01로 시작해서, 5번의 epoch동안 학습률에 진전이 없다면 10배로 줄어들고, 10^-6보다 작아지면 학습을 멈추도록 한다

### 4.3 study of deep recursion
![number of recursion](https://postfiles.pstatic.net/MjAxOTAyMTFfMjE1/MDAxNTQ5ODU2NDM4NzAx.OU2YVMHRiKw1UnPFHVUjsgCoiq9yQeWdwDGFTj4Gy70g.TQk0qhJSXpSLfxG092b2jGO4u0Ucu_AnIPzgU5SiwIsg.PNG.nogadahalf12/recur.png?type=w773)
- 4개의 동일한 (ensemble의 가중치를 제외하고) 모델을 recursion 횟수만 달리하여 학습시킨 결과, recursion 횟수가 많을수록 PSNR이 높게 나왔음
- 더 깊은 recursion과 큰 이미지 context, 비선형성을 통해 성능을 높일 수 있음

![ensemble](https://postfiles.pstatic.net/MjAxOTAyMTFfMjU4/MDAxNTQ5ODU2OTMyNDIy.lydTojrl92p0Pr7fC5jmkCT74dx9lMoyxwmfepb7NHMg.l4oRalaQR1E0mFpR_BMpb4vH8Det4fnqGF-BsbNhNNwg.PNG.nogadahalf12/recur2.png?type=w773)
- ensemble output이 높을수록 개별 이미지에 대한 결과가 좋아짐
* (recursion이 많을수록 결과가 좋다고 했는데 왜 해당 그래프는 지속적으로 상승하는 모양이 아닐까?)

### 4.4 comaprision of SOTA
![comparison](https://postfiles.pstatic.net/MjAxOTAyMTFfMzAw/MDAxNTQ5ODU2NDM4Nzkx.VyJHxi5ZoBY4aPaAKQ2Fmhw_lK1Mb5axDd_XcvpL0acg.zh5PqP0mwRnBaNYS5mVnyyZd_ZtRKlgIMTYQRQ0c5qEg.PNG.nogadahalf12/ec8aa4ed81aceba6b0ec83b7-2017-06-08-ec98a4ed9b84-8-51-381.png?type=w773)
- VDSR과 비교해 서로 비슷한 수준의 성능을 보여준다

![comparison2](https://postfiles.pstatic.net/MjAxOTAyMTFfMTY1/MDAxNTQ5ODU3ODc1NDgy.rVZTnFAbximUr7DIOda68RclRyu_dGONwRjIeWXkpOMg.bXOc63MIRbbgYhmO7r79hXtbdi6jfHY_1WAJ82nYfJYg.PNG.nogadahalf12/comp.png?type=w773)
- VDSR과 DRCN이 각각 (c)와 (d). 비슷비슷하다

## 5. Conclusion


SR에서의 Deeply Recursive Convolutional Network를 제안.
1. recusrive inference layer에서 weight를 재사용하여 parameter efficient하게 하였고 large image context를 고려할 수 있게 하였다.
2. Training의 어려움을 극복하기 위해, recursive-supervision과 skip connection을 사용하였다. 
결과적으로 위의 네트워크를 이용하여 기존의 methods 성능보다 훨씬 뛰어넘었다.
향후에는 Recursive layer의 depth를 더 늘려서 더 큰 receptive field를 고려할 수 있도록 하는 연구도 진행될 수 있겠으며 image denoising과 같은 분야에도 위의 네트워크의 컨셉을 도입할 수 있을 것으로 기대된다.


## ETC