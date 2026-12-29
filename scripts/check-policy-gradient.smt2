; Run with z3 scripts/check-policy-gradient.smt2. Every query should be unsat.
; Two-step fixed-horizon counterexample for the A.3 derivation.
; pi_p(1)=p and pi_p(0)=1-p at both steps, with independent actions.
; r0 = -3*a0, r1 = 4*a1, gamma = 1/2.
; J(p) = (-3 + 4/2)*p = -p. The derivative is -1.
; P(a)*d(log P(a))/dp = dP(a)/dp for 0<p<1.
; Setting 'w' to gamma retains the outer discount. Setting 'w' to 1 drops it.
(set-logic QF_NRA)
(declare-const p Real)
(assert (and (> p 0) (< p 1)))
(define-fun prob ((a Real)) Real (ite (= a 1) p (- 1 p)))
(define-fun dp ((a Real)) Real (ite (= a 1) 1.0 (- 1.0)))
(define-fun g0 ((a Real) (b Real)) Real (+ (* (- 3) a) (* 0.5 4 b)))
(define-fun expReward ((a Real) (b Real)) Real (* (prob a) (prob b) (g0 a b)))
(define-fun term ((w Real) (a Real) (b Real)) Real
 (+ (* (dp a) (prob b) (g0 a b)) (* (prob a) (dp b) w 4 b)))
(define-fun grad ((w Real)) Real
 (+ (term w 0 0) (term w 0 1) (term w 1 0) (term w 1 1)))
(echo "The four trajectories give J(p) = -p")
(push)
(assert (not (= (+ (expReward 0 0) (expReward 0 1) (expReward 1 0) (expReward 1 1)) (- p))))
(check-sat)
(pop)
(echo "Discounted gradient = -1")
(push)
(assert (not (= (grad 0.5) (- 1))))
(check-sat)
(pop)
(echo "Omitting gamma^t gives +1, reversing the direction")
(push)
(assert (not (= (grad 1) 1)))
(check-sat)
(pop)
(echo "Three-step example in Section 6.1, discount 0.9")
(push)
(assert (not (and
  (= (+ (* 0.3 5.23) (* 0.9 (- 0.2) 4.7) (* 0.9 0.9 0.1 3)) 0.966)
  (= (+ (* (- 0.1) 5.23) (* 0.9 0.4 4.7) (* 0.9 0.9 0.2 3)) 1.655))))
(check-sat)
(pop)
(echo "Three-step loss = 5.782")
(push)
(assert (not (= (+ (* 0.4 5.23) (* 0.7 0.9 4.7) (* 0.3 0.9 0.9 3)) 5.782)))
(check-sat)
(pop)
; At any time t, let w=gamma^t and G_t = r_t + gamma * G_(t+1).
; The identity propagates the episode discount back one step, with G_T=0.
(echo "Backward recurrence for any time weight w")
(declare-const w Real)
(declare-const gamma Real)
(declare-const reward Real)
(declare-const tail Real)
(push)
(assert (not (= (* w (+ reward (* gamma tail))) (+ (* w reward) (* (* w gamma) tail)))))
(check-sat)
(pop)
(exit)
