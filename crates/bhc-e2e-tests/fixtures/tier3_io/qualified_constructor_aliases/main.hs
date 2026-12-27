module Main where
import qualified Data.Maybe as M
import qualified Data.Ord as O
import qualified Data.Bool as B
import qualified Prelude as P
import Prelude
f :: M.Maybe Int -> Int
f (M.Just n) = n
f M.Nothing = 0
main :: IO ()
main = print (f (M.Just 3), f M.Nothing, O.LT, B.True, P.Right 3 :: P.Either Int Int, M.fromMaybe 1 P.Nothing)
