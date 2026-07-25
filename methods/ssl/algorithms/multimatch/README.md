# MultiMatch

중앙 Query SSL용 MultiMatch 구현이다. USB 기본값과 같이 독립적인
`Linear(hidden, hidden) -> GELU -> Linear(hidden, classes)` MLP head 세 개를 쓰며,
head별 supervised CE, FreeMatch 선택, agreement/confidence 기반 pseudo-label 가중치,
APM cutoff를 유지한다.

`multimatch_usb_v1` preset은 USB AG News recipe처럼 `no_low: true`를 사용하므로,
APM cutoff의 음수 percentile도 그대로 사용한다.

원문 비교 기준과 의도적인 TraceMind 경계 적응은 `original_spec.py`에 둔다. 추론은
세 head logits 평균을 사용하며, 비선형 MLP ensemble은 linear classifier artifact로
축소하지 않는다.
