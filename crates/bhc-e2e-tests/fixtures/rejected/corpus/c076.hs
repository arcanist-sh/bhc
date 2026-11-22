-- expect: error[E0001]: type mismatch: expected `Set`, found `[]`
import qualified Data.Set as S
main :: IO ()
main = print (S.member 1 [1])
