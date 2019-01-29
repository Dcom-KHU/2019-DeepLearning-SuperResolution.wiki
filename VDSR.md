VDSR [paper](https://cv.snu.ac.kr/research/VDSR/)

## Abstract.


## 1. Introduction
(김한주)

## 2. Related Work
(배준기)

## 3. Proposed Method
### 3.1 Proposed Network
- 첫번째와 마지막 레이어를 제외하고 d레이어를 사용(3 * 3 spatial region을 연산하는 64개 채널 : 3 * 3 *6 4) 
- 첫번째 레이어는 입력 이미지 연산, 마지막 레이어는 이미지 재구성에 사용(3 * 3 * 64의 단일 필터)
- 깊은 네트워크를 사용하는 것의 문제점은 convolution이 일어날 때마다 feature 맵의 사이즈가 줄어듦
  - ex) (n+1)*(n+1) 입력이미지가 receptive field size n*n인 네트워크를 거치면 출력이 1*1
- center-surround
  - 문제점 : 
  - 해결 : feature map 사이즈를 모두 같게 하기 위해 convolution 전에 pad zero를 함 -> 좋은 결과
### 3.2 Training 
- 

## 4. Understanding Properties
(윤영빈)

## 5. Experimental Result
(정준현)

## 6. Conclusion
(신은섭)

## ETC. 각자의 생각
- (김한주) 
- (윤준현)
- (배준기)
- (정준현)
- (윤영빈)
- (신은섭)