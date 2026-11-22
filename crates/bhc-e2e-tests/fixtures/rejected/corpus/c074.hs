-- expect: error[E0040]: No instance for `Num [a]`
import Data.List
main :: IO ()
main = print (sortBy compare 1)
