"""Compact Unicode 16.0 character-class and NFC quick-check 2-level table for native pre-tokenizers."""

from __future__ import annotations

import base64
import zlib

# Encodes 4 bits per Unicode codepoint U+0000..U+10FFFF:
#   bits 0..2: class (0=P, 1=Ll, 2=Lu/Lt, 3=Lm/Lo, 4=M, 5=N, 6=WS, 7=NL)
#   bit  3   : NFC_QC != YES suspect flag
UCD16_NUM_INDEX = 4352
UCD16_NUM_PAGES = 144

_UCD16_B85 = (
    "c-rk7S(_s_QMT}sWE!wNnES950^!ymb~&cGNw~pb7|sR4wc)-AHwl{n!;$diFYF^v`+fU3JTzaw@X)`7-$0erQcG&7kFm$=NnE>j"
    "Pj{=NQmLv`hfD@T`mE8VXWwz>U3<xMp8LG<WV-+S*$ZCyq8Gp9r7wH=D_%KYu)ANy*gcHBn!V=U*Rt2W{tavvgE!931>Q7!Ge3BX"
    "cxw-o%d8EqyzT9?cf9j3eb>9+^WOK(-v5CQ-gp0pKKzl7e(d9)_~fUS4}ALQGsmC(+~>dWMd<5GSHEnqzJi^9)g9}>+3aiaalWoD"
    "v)MPk$-Z^%p$NU-#;@;ux0UMe&A$HwbMr&*<&PNqG5g6+fA;fVJp4<>eua;I{hQzZj{W`*?2$+R$k_GA9%t-Nc5}vN7Xtq5KlsZ@"
    "u-#vqI{Djd_V;S}ul$2W=Kq9u|0LVN4tB7E9qeESJJ`Vvo-Xju9Se5w%mo7Q;6o1+4VTL6F#=rYcH<!-<B0_WiA`*f_!K)BlO;VK"
    "+1T)z+SvFtZGc4yu|^DDE%3r7j4h_nIeg>&1fMMy(}U?m2z*oT3Gt?l0K@_6V!`xX3+y|0LIWZCDnSTj4yBr3#Tj8b-J6pA$-U6U"
    "bv7Krd`plERwHgP0q(f7o6cc&QMriCvc{%N5)%d1yo6Dh*GU?3m~4n96vHgcrYuW}O!3_UO1Pko*s66%ymlJ$s>4z*L@N3M#{q!M"
    "G*5~`$bJOndi>mL?aU(KeFl;!sjbJs`G7>yj5v7md5#yu7Z<I(r|xsEgjy~^oFcs<{t`9KBsHy&v{L|4s3~zn6aGaxwOB;)LxDt+"
    "N}dDPC4GdP-qiR4FNDG?Nqrsv7T*&jL76~&L?$;+>7Hh3A#%wdiH|Js@$rEiA7%{rTHN&b_&1j?BlH`5NxvKk=;vnsWgjG!^dk;T"
    "g5np!`_kqh{RPYd$Ion$I38)aPvvM-xZ^8)IljaP^aRD#rXPDL`5(aNHGG&cHT36td{M)%1kT{2#N~i?S>wwoK$DXHN-8~}gfAkW"
    "Cn%dqf{S6cwo=4nnw1M<4^Z?HGieWy=PvP_8+_10l*9_(Yy$>tGh~R9kY%u7g}8-Nfv-dLg>Va|RH;!?XaiNZfeCh-kOpY6cd4GY"
    ")MBZTDZYg!sjb_&Qi_5Ewvst`5kb2>8SGE`TG7)rLzgj8x1>o?*Vy|u9NJ-w7DA*UAj?VvNabcI=;Qjq3J@-K&>t#meZ}=FNH=r>"
    "hD>dm)*k7aBc;36ds|<@UKS1dTlXN)@`10B8{_TRGuWXlJ@3v1**>qiLU}hngy^RwtwdiVE==i1$HwuV>rO_E_D{M!adLBIY+d`B"
    "1^CGWetpyi7e(5#eyI`|cfB-kh>u>HZV~kRoQ`AiV@Zse7mxKP?fPO6u{*;#GxM}KmkRWDVIQGke}2-oE9{3NE`Wn}EvUy)YlF6M"
    "Hi}fnTcotf`o8vj4xpbur6AP4ybdPp#_&!8*Bdv6WCBgu4dC}v6MTN6o?j>by9RK{mC0*<P+x(0ep&j@gu8ZwlDM2l6k-U@0S55X"
    "Ip!Mh!Ck|Du`y!@VjoBb-vKy42FEeD=YgPKc9G%HJGPg$<3{M;$@)mS2rFA(*xvaUCevbUI$fZhWc|$)80-1sKgCpfk|Fy$CS*)n"
    "Hg27_$UJv|nD907sd*(~;G0^JON1ZU_e&MWU{ncC8tvmB(=2h)0NnzM$Ot|Ca&!=a`*~a37gVaivt>lfVyd_7sFmmKsc&X{O3pYA"
    "@lzLNa>_tNiSyE*;_hQnbRbrR>H(dT1Zlsd#fqTs1$IdOP3MaP2ZJ&EZ*HI&nU2Ts_t0X<-3J2wwNxl~(DA|(avYIoe`SmI_{Wh`"
    "JMBm~&jWs~#HqW~p>?Drn!n5)KgaTua%-I<X)g;^HLsFx&fs}`_L!%E(4fevv%<viSma5$=v04f`yI~L2qE2U67$<Tc=9rv7M#yo"
    "HQvkiN86rm2Z+PNTX;Q$>tTl^*V*U}*d<-X!@?dRH~%derdsd8|Gm?jdy=k|4KH8Ke7832xd&7Ua@P-O@k=axy4HQ8d%d-1il*d^"
    "`p^g;xCo{HRT08r?|S!7O5Aj2z@Kl5HcUF_%)WoNvi}%hcjHQ5_2yXLoLyx(!mm+~&!KuHiRHqU5m&5h?9o+U_0ok-8q|9Y%TJem"
    "-<&AW*CA7?q7??O;{oZhPXw1Nl&|#GpGRE#E^eVz%ZMf6l-N~4#anxbWj!TFwLZ1VD;2V(>lfDZrmOhRpqRo)dPIlw0_%e4Mb%;_"
    "g0)vaZR<8U8hQ7}A^O~Y!SAt@p+|n&<v%6vy%+nO&3^QcE~3?)q1oTVFi^%dWLE6`Nc+dOB4-eHI7)o`@=v26!$73WdNgv+_uh}N"
    "&&%GrNPpm}S3L08)v&Hdjx_koTBNNNoFp`H@a|P5AZ@@+s_L&VPbMBpqv1!{L=9ALMVjf)b*>+4)rmScL#b1{bo%A>nd9k(yj_2="
    "#>(wpXk4#y&6g@3Y&d_BRp&3%`3a7pnCzgi>vKG4!nqtO$#D8bS{}&BlCJunSLG6F=uJgO`(d50;Z1p(_4+>!@x(8DnIdKn`jhg6"
    "M2!9>)=}S%1v>HT>ss<G|BRleJ?o(Py`asP^VClXzuG0KM*+%xnikD@zR-L~gFvL*om8$%oFRl<av(G9iWXt9(#Gq_+O2<msTc1>"
    "4u<5q)=Y!@UOgZn^&@skNBU^UgUt~?kzM5;y_^Oj5o}4%(ax-WJ(O&bB99%;am>7$R}X!xuiNPS^WST)=e394=YQ7bV$^KUn)zv)"
    "by_(B8{+pSk5P4+&nEX@|D5-2m79PcOMB+cW9?o4HN2&&`h&3S#L_x=E!^7WX8A)mw$F6-r(y<v9d-jksJ!6}lN|@Pj#v6$#m4M+"
    "vt{4#aKWksCC@xip>o}oGtBUqQvFnA<Lh>=BC*=OrSkp8PS>LQEkDN<|NR;1a(4ALz{$zUe}TG8QI(ZHsVZt|z49R4$;rw`=~kS6"
    "yq>js{&TeM{mt3g{5ON>n+k@E4ClkSD$GnK<FP5oG>kLHbHZg2r}hS(4N3h?XR0^<X5#SFp?lyVZtCSU9_BT;6-n$zl|_}7A<oZ>"
    "vg$WTUFFX^$UTr1@4@B_ihZVEnvyJu{|+?nOJrx?hr=68nHAG^nr^>8;Xu-s-`sSbXuHN2#nHM9cz-&m<@eDI1o`?%ZPKZJSu0ek"
    "A2V-TUUAu&9$Uh{(JK8cH+87pua0v{)el%vO1O*zIDmSN09SpQo6FLhUAx18iaYn+{F%|V*sYBRp>2&fP2STWq}%E|DP4`ewab6|"
    "3DGUkKYH=<4L$tN+X8z0{{vqRY~K"
)


def load_ucd16_tables() -> tuple[bytes, bytes]:
    """Return ``(page_index[4352], pages[num_pages * 128])`` for C lookup."""
    raw = zlib.decompress(base64.b85decode(_UCD16_B85))
    return raw[:UCD16_NUM_INDEX], raw[UCD16_NUM_INDEX:]
