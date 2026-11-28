-- base functions that were stubs or out of scope: liftM3..5 and liftA3,
-- Data.Void, qualified Data.Foldable folds, NonEmpty's `NE.:|`,
-- Semigroup.WrapMonoid, a constructor operator as a value, and a local
-- MonadFail helper passed to >>=.
import Control.Applicative (liftA3)
import Control.Monad
import qualified Control.Monad as M
import qualified Data.Foldable as Fold
import qualified Data.List.NonEmpty as NE
import qualified Data.Semigroup as Semigroup
import qualified Data.Sequence as Seq
import Data.Void

data P a b = a :&: b
infixr 5 :&:

pairs :: [P Int Char] -> [(Int, Char)]
pairs = map (\(a :&: b) -> (a, b))

absurdly :: Either Void Int -> Int
absurdly (Left v) = absurd v
absurdly (Right n) = n

parseBool :: Int -> Maybe Bool
parseBool n = Just n >>= toBool
  where
    toBool 0 = return False
    toBool 1 = return True
    toBool _ = Nothing

main :: IO ()
main = do
  print (liftM3 (,,) (Just (1 :: Int)) (Just 'x') (Just True))
  print (liftM4 (\a b c d -> a + b + c + d) [1, 2] [10] [100] [1000 :: Int])
  print (M.liftM5 (,,,,) (Just 1) (Just 2) (Just 3) (Just 4) (Just (5 :: Int)))
  print (liftA3 (,,) (Just 'a') (Just 'b') (Just 'c'))
  print (absurdly (Right 4), map absurd ([] :: [Void]) :: [Int])
  Fold.mapM_ print (Seq.fromList [1, 2 :: Int])
  Fold.sequence_ [putStrLn "x", putStrLn "y"]
  print (NE.toList (1 NE.:| [2, 3 :: Int]))
  print (Semigroup.unwrapMonoid (Semigroup.WrapMonoid "ab" <> Semigroup.WrapMonoid "cd"))
  print (pairs (zipWith (:&:) [1, 2] "ab"))
  print (map parseBool [0, 1, 2])
