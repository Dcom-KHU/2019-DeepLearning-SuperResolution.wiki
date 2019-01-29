VDSR [paper](https://cv.snu.ac.kr/research/VDSR/)

## Abstract.
- VDSR은 image-net 분류에 사용된 vgg-net에 영감을 받아 깊은 CNN을 사용(20 weight layer).
- 작은 필터를 깊은 네트워크에서 연속적으로 많이 거치면서 효율적으로 유의미한 정보 추출 가능
- VDSR은 deep network의 복잡한 계산 문제를 residual learning으로 해결
- learning rate를 올려 학습 속도를 높임.
- VDSR은 이전의 방법보다 정확도가 높고 선명도 또한 돋보인다.

## 1. Introduction
(김한주)

## 2. Related Work
(배준기)

## 3. Proposed Method
### 3.1 Proposed Network
![constructure](https://user-images.githubusercontent.com/30404630/51880399-75473180-23ba-11e9-97c8-0a7868c11424.png)
- 첫번째와 마지막 레이어를 제외하고 d레이어를 사용(3 * 3 spatial region을 연산하는 64개 채널 : 3 * 3 *64) 
- 첫번째 레이어는 입력 이미지 연산, 마지막 레이어는 이미지 재구성에 사용(3 * 3 * 64의 단일 필터)
- pooling과 같은 차원 줄이기 방법은 사용하지 않음
- residual learning을 위해 skip connection
- center-surround : 중앙의 pixel을 추론하기 위해 주변의 pixel을 사용 
  - 장점 : 불량조건 문제에 주변 이미지가 제약을 주기 때문에 유용
  - 문제점 : 요구되는 주변 영역이 클 경우에 유용하지 않다. crop 후에 이미지가 너무 작아질 수 있다.
  - 해결 : feature map 사이즈를 모두 같게 하기 위해 convolution 전에 pad zero를 함 -> 좋은 결과
- network를 거쳐 이미지 detail이 예측되면 ILR 이미지를 추가하여 최종 HR 이미지를 생성
### 3.2 Training 
- x를 ILR(interpolated low-resolution), y를 HR로 둔다.
- y^ = f(x) 관계를 유추하는 모델 f를 학습(y^은 목표 HR이미지 평가)
- Loss : MSE 방법
#### 3.2.1 Residual learning
![residual image](https://user-images.githubusercontent.com/30404630/51880396-74ae9b00-23ba-11e9-85da-80f110ce4848.png)
- SRCNN : 많은 weight layer를 가짐으로써 long-term memory가 필요한 end-to-end 관계가 됨-> vanishing / exploding gradients 문제
- residual image r의 관계식 : r = y - x(대체로 r은 0이거나 작은 값)
- loss function : 1/2 ‖𝐫−𝑓(𝐱)‖^2
- residual image는 VDSR network의 loss layer에 반영됨
- loss layer 입력 값 : residual estimates, network input(ILR image), ground truth HR image
- final SR result = f(x) + x
- [훈련은 역전파에 기반한 mini-batch gradient decent를 사용하여 regression objective를 최적화함으로써 수행](https://arclab.tistory.com/150)
- SGD momentum : 0.9로 설정
- 훈련은 weight decay에 의해 정규화(L2 penalty : * 0.0001)
#### 3.2.2 High learning rates for very deep networks
- 낮은 learning rate : 수렴 속도가 늦음 
- 높은 learning rate : 수렴 속도 빠름 but vanishing / exploding gradients 문제
- 높은 learning rate(0.1)로 발생하는 문제를 adjustable gradient clipping을 통해 해결
#### 3.2.3 Adjustable gradient clipping
![gradient clipping](https://user-images.githubusercontent.com/30404630/51880397-74ae9b00-23ba-11e9-8fc5-2fde56f4c3b7.png)
- [gradient clipping](https://dhhwang89.tistory.com/90) : gradient의 최대 갯수를 제한하고, gradient가 최대치를 넘게되면 gradient의 크기를 재조정
  - 문제 : 활성화 함수의 미분 값이 매우 클 경우 outfitting이 일어나 cost function 값이 매우 커질 수 있음 -> learning rate 줄임 -> 학습 속도 감소, local minima에 갇힐 가능성
  - 해결 : gradient clipping 사용
- adjustable gradient clipping : 학습 속도를 담금질할때 마다 gradient clipping을 조정
  - [−𝜃/𝛾,𝜃/𝛾] (𝛾 is current learning rate) -> learning rate 수치가 변경될때 마다 clipping 범위가 바뀜.
#### 3.2.4 Multi-scale
![multo-scale](https://user-images.githubusercontent.com/30404630/51880398-75473180-23ba-11e9-9485-d56f784fd104.png)
- 각각의 scale factor 훈련 데이터 셋을 하나의 데이터 셋으로 통합
- parameter들이 정의된 모든 scale factor를 거쳐 공유됨 -> 네트워크 저장 / 복원의 경제적 방법
- input patch size = receptive field size
- mini-batch : 64 sub-image
- MatConvNet package 사용
## 4. Understanding Properties
(윤영빈)

## 5. Experimental Result
(정준현)

## 6. Conclusion
(신은섭)

## ETC. 각자의 생각
- (김한주) 
- (윤준현) : ESPCN에 비해 수식과 관련된 것이 간단해서 이해하기 쉬웠다. residual image를 활용해 보간된 저해상도 이미지를 고해상도로 dimension 변화 없이 SR한 것이 새로웠다.
- (배준기)
- (정준현)
- (윤영빈)
- (신은섭)