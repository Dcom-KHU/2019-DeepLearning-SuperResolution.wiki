DRCN [paper](https://cv.snu.ac.kr/research/DRCN/)
## 0. Abstract
## 1. Introduction
## 2. Related Work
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
    * 서로 다른 예측 손실로부터 역전파 된 모든 그라디언트를 합산하면 스무딩 효과가 나타남. 하나의 역전파 경로를 따라 사라지는/폭발하는 그라데이션의 효과가 완화됩니다. (???????)
    * 재귀가 너무 깊은 경우 초기 예측이 너무 높은 가중치를 받음
    * 추가 재귀를 통해 얻는 이득에 한계가 있음
* skip-connection: 재귀 레이어의 중간 예측값들(input값 포함)이 뒤를 건너 뛰고 바로 reconstruction에 입력됨
    * 문제2 해결
    * 매우 유사한 정보가 레이어를 계속 거치는 비효율성 해결
* 중간 예측 값 yd = f3(x, g(d)(f1(x)))
    * f3(x,Hd) = x + f3(Hd) 으로 동작해도 충분한 목적을 달성함


## 4. Experiment Result
## 5. Conclusion

## ETC