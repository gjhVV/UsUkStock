# 외부 퀀트 프로젝트 검토와 적용 제안

검토 대상은 TradingAgents, Freqtrade, Qlib, NautilusTrader, LEAN, Hummingbot,
Alpaca MCP의 공개 저장소 구조와 README·공식 문서다. 이 문서는 기존 시스템의
일봉 데이터, 무누수 피처, T+1 백테스트, walk-forward 진화 구조에 맞는 개선만
선별한다. 다른 프로젝트 전체를 런타임 의존성으로 추가하지 않는다.

## 적용한 개선

### TradingView: 차트 기반 코어 신호 관측

TradingView를 전략 데이터 공급원이나 주문 브리지로 연결하지 않고, Python이
계산하는 기초자산 추세·20일 변동성 타게팅 코어를 일봉 Pine 진단 지표로 대조한다.
LSE 차트에서는 직전 완료된 미국 거래일을 사용하고, 일봉 종가 확정 후 추세 전환
알림을 낸다. 이는 전체 Python 목표 비중과 동일하지 않으며 ML, 매크로, 정지 규칙,
리밸런스 밴드를 포함하지 않는다. 자세한 사용과 한계는
`docs/TRADINGVIEW_INTEGRATION.md`에 기록했다.

### Freqtrade: 전략 결과까지 확인하는 lookahead 검사

Freqtrade는 지표 검사에 그치지 않고 전략 신호를 재계산해 미래 정보에 민감한
결과를 탐지하는 `lookahead-analysis`와 초기 데이터 길이에 따른 지표 변화를 보는
`recursive-analysis`를 제공한다.

우리 기존 테스트는 지표와 LSE의 미국장 시차를 확인했지만, 전략 가중치 생성 단계의
미래 민감도는 별도 확인하지 않았다. `test_strategy_weights_strict_zero_leakage`를
추가해 cutoff 뒤의 모든 수치 피처와 ML 확률을 바꿔도 cutoff까지의 가중치가 동일한지
검증한다. 미래 데이터 변경에 따른 전략 가중치 차이는 테스트 실패로 드러난다.

- [Freqtrade lookahead analysis](https://github.com/freqtrade/freqtrade/blob/develop/docs/commands/lookahead-analysis.md)
- [Freqtrade recursive analysis](https://github.com/freqtrade/freqtrade/blob/develop/docs/commands/recursive-analysis.md)

### Qlib·NautilusTrader: 재현 가능한 실험과 동일한 시간 의미

Qlib은 데이터 준비, 학습, 추론, 신호 평가, 백테스트를 하나의 실행으로 묶고 실행별
아티팩트를 기록한다. NautilusTrader는 백테스트와 라이브에 같은 시간·실행 모델을
쓰는 것을 설계 원칙으로 삼는다. 둘 다 연구 결과와 이후 실행 사이의 추적성을 높이는
좋은 방향이다.

우리 코드에는 이 방향을 적용했다. 유전 탐색의 종목별 난수 seed를 Python 프로세스별
`hash()`에서 안정적인 CRC32 기반으로 바꿨다. 진화 이력에는 실행 설정·런타임 버전·Git
revision과 코드 변경 여부, 피처 데이터 지문, 자산별 OOS 날짜와 지표, 승격 판정 및
incumbent/challenger genome을 보존한다. 같은 날 다른 설정의 실험을 각각 남기며
동일 지문 재실행만 멱등 처리한다.

- [Qlib workflow management](https://github.com/microsoft/qlib/blob/main/docs/component/workflow.rst)
- [Qlib experiment recorder](https://github.com/microsoft/qlib/blob/main/docs/component/recorder.rst)
- [NautilusTrader architecture](https://github.com/nautechsystems/nautilus_trader#why-nautilustrader)

## 프로젝트별 적합도

| 프로젝트 | 이 시스템에 유용한 설계 | 현재 적용 판단 |
| --- | --- | --- |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | 펀더멘털·매크로·퀀트·리스크 분석 역할 분리, 출처를 붙인 조사 보고서 | 현재는 ETF 일봉 전략 백테스트가 핵심이다. LLM 조사 내용을 수치 시그널에 넣으면 데이터 출처·시간·재현성 검증이 필요하므로 전략 입력으로는 보류한다. 별도의 참고 보고서 기능에 적합하다. |
| [Freqtrade](https://github.com/freqtrade/freqtrade) | lookahead 및 recursive 분석, dry-run, 체결·수수료 민감도 검토 | 전략 가중치 미래 누수 회귀 테스트를 적용했다. Crypto 거래소 추상화는 주식·ETP 데이터와 LSE 시차 모델을 대체하지 않는다. |
| [Qlib](https://github.com/microsoft/qlib) | point-in-time 데이터, config 기반 전체 실험 실행, recorder와 아티팩트 추적 | 실험 재현성과 데이터 시점 메타데이터를 참고한다. 전체 프레임워크 도입은 현재 데이터 규모와 독립 모듈 구조에 비해 크다. |
| [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) | 결정적 event-driven 백테스트, 주문 lifecycle, backtest/live 공통 시간 모델 | 실제 체결·브로커 브리지를 만들 때 참고한다. 현재 일봉 T+1 백테스트에 Rust 엔진을 추가하면 얻는 이득보다 시스템 교체 비용이 크다. |
| [LEAN](https://github.com/QuantConnect/Lean) | 데이터·체결·브로커 모듈이 분리된 확장형 실행 엔진 | 다양한 자산·브로커에서 같은 전략을 운영할 계획이 구체화되면 비교한다. 현재 코어를 LEAN으로 옮기는 작업은 연구 개선보다 플랫폼 이주에 가깝다. |
| [Hummingbot](https://github.com/hummingbot/hummingbot) | 재사용 가능한 controller와 주문 lifecycle executor, paper 실행 | 향후 KIS/Alpaca 브리지에서 주문 상태·취소·부분 체결·손실 차단 설계를 참고한다. 시장조성·암호화폐 커넥터는 현 시스템 범위가 아니다. |
| [Alpaca MCP](https://github.com/alpacahq/alpaca-mcp-server) | MCP toolset 제한과 paper 계정 연동 | 외부 주문 기능이므로 현재 전략 엔진에 추가하지 않는다. Alpaca paper 운영을 명시적으로 시작할 때 별도 execution 경계에서 검토한다. |

## 다음 우선순위

1. SOXL.L live OOS ablation을 실행했다. `vol_target_ann=20` 후보가 207개 OOS bar
   (2026-03-03~2026-12-24)에서 자산과 UK 실제 포트폴리오 기준을 통과해 champion v2로
   반영됐다. [실험 보고서](experiments/2026-12-27-soxl-volatility-ablation.md)를
   참조한다. 보유 기간이 1년 미만이므로 새 out-of-time 기간에서 계속 관찰한다.
2. 다음 OOS 실험에서 포트폴리오 종목별 손익 기여와 최대 기여 종목 제외 결과를 추가해
   개선이 한 종목에 기대는지 확인한다.
3. 방어 레이어 제거는 비용·CAGR·MDD·거래 수를 포함한 동일 구간 paired ablation에서
   반복적으로 효과가 없다는 근거가 쌓인 뒤 진행한다.
4. 실제 주문 연동은 paper-only·dry-run·주문량 상한·일일 손실 차단·거래 내역 대사
   경계를 갖춘 별도 execution 모듈로 설계한다.

외부 프로젝트의 아이디어는 참고 근거이며, 우리 전략의 수익 개선을 입증하는 결과로
간주하지 않는다. 전략 변경 및 champion 승격은 자체 OOS 평가를 통과해야 한다.
