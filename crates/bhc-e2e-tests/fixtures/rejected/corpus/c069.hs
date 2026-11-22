-- expect: error[E0001]: type mismatch: expected `Map a`, found `[]`
import qualified Data.Map as M
main :: IO ()
main = print (M.lookup 1 [1])
