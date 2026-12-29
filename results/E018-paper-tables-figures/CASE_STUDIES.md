# Appendix — attribution case studies

Six SpamAssassin/Ling-Spam emails only (never Enron). Snippets ≤30 words. Personal names and usernames are replaced by [NAME] in snippets and [REDACTED] in highlights; company, product and place names are kept. Highlights are associations with the uncalibrated margin, not causal effects.

## Case 1 (test_idx=1168, SpamAssassin, label=0)
Confident error; XGB calibrated confidence=0.996.

> CuteFTP exclusive: OmniPage Pro with DNS Say goodbye to paper. Dear GlobalSCAPE Customer, GlobalSCAPE has partnered with ScanSoft to offer you the latest version of OmniPage Pro, for just $99.99*

- logistic_regression: you (+0.778), your (+0.733), 2002 (-0.382), the (-0.358), to (-0.355)
- xgboost: 2002 (-0.742), your (+0.638), money (+0.606), enron (+0.485), remove (+0.470)
- distilbert_matched: cuteftp (+1.040), $ (-0.732), 2002 (-0.673), $ (-0.659), microsoft (+0.487)

## Case 2 (test_idx=6571, SpamAssassin, label=0)
Confident error; XGB calibrated confidence=0.995.

> Blatantly stolen from a friend's LJ Hello Fork, [URL] This kid has -way- WAY too much time on his hands. -- Best regards, [NAME] mailto:[EMAIL]

- logistic_regression: hello (+0.377), [REDACTED] (-0.348), fork (-0.259), best (+0.218), php (+0.212)
- xgboost: hello (+1.046), php (+0.566), the (+0.510), best (+0.395), enron (+0.381)
- distilbert_matched: hello (+0.419), fork (-0.411), net (+0.199), blatantly (+0.197), friend (+0.185)

## Case 3 (test_idx=1986, SpamAssassin, label=0)
Uncertain but correct; XGB calibrated confidence=0.540.

> Struts 1.1 Article, JavaServer Faces Tech Talk, iXML & Widget Pages Patterns, JRun 4.0 Review ================================= TheServerSide Connection -Your J2EE Community Newsletter- ================================= September 4, [NUM] Circulation: [NUM] [NUM]+ No.

- logistic_regression: 2002 (-0.452), java (-0.387), software (+0.329), your (+0.173), no (+0.141)
- xgboost: 2002 (-1.035), software (+0.575), september (-0.453), the (+0.426), some (-0.409)
- distilbert_matched: javaserver (-1.243), 2002 (-1.102), your (+0.947), tech (-0.864), . (-0.623)

## Case 4 (test_idx=6260, SpamAssassin, label=1)
Uncertain but correct; XGB calibrated confidence=0.591.

> HAWAI`I & ENENKIO KINGDOMS AMERICANS SHAME ! Reply From EnenKio The following message was recieved Saturday, 13 July [NUM].=20 Nothing has been amdended or changed. I hold no responcibility for

- logistic_regression: the (-0.960), enenkio (+0.485), to (-0.309), on (-0.154), of (-0.154)
- xgboost: investment (+1.017), 2002 (-0.597), enron (+0.331), your (-0.278), offer (+0.268)
- distilbert_matched: hawai (-2.975), the (-1.071), the (-0.922), enenkio (-0.624), enenkio (-0.586)

## Case 5 (test_idx=546, Ling-Spam, label=0)
Confident correct; XGB calibrated confidence=1.000.

> lfg ' 98 lfg98 : international lexical functional grammar conference 30 june - 2 july [NUM] the university of queensland , brisbane , australia further information : * registration *

- logistic_regression: 30 (-0.552), 00 (-0.510), edu (-0.341), 11 (-0.248), 10 (-0.172)
- xgboost: linguistics (-1.054), edu (-1.044), university (-0.783), your (-0.365), 12 (-0.321)
- distilbert_matched: grammar (-1.428), : (-0.659), lexical (-0.641), : (-0.469), : (-0.428)

## Case 6 (test_idx=3800, SpamAssassin, label=0)
Confident correct; XGB calibrated confidence=1.000.

> RE: [Razor-users] spamassassin+razor2 [NAME], Thank you very much, it solves the problem!!!! [NAME] -----Original Message----- From: [EMAIL] [mailto:[EMAIL]]On Behalf Of [NAME] Sent: September 5, [NUM] 4:38 PM To:

- logistic_regression: razor (-0.825), users (-0.492), 2002 (-0.360), the (-0.338), net (+0.169)
- xgboost: wrote (-1.084), listinfo (-0.701), 2002 (-0.700), re (-0.659), pm (-0.562)
- distilbert_matched: [REDACTED] (-1.131), [ (-0.704), the (-0.559), [REDACTED] (-0.496), razor (-0.463)
