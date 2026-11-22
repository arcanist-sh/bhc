-- expect: error[E0040]: No instance for `Num (a, b)`
import qualified Data.Map as M
main :: IO ()
main = print (M.toList (M.fromList [1,2]))
