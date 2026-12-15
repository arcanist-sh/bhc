module R (module X1, Tok2, mk) where
import X1
import qualified X2 as Y
type Tok2 = Y.Tok
mk :: Char -> Y.Tok
mk = Y.Sym
