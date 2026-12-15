-- `Fail.fail` through a qualified Control.Monad.Fail import is the
-- Prelude's `fail`, at whichever MonadFail the caller picks.
import qualified Control.Monad.Fail as Fail
import Control.Monad.Fail (MonadFail)

safeDiv :: MonadFail m => Int -> Int -> m Int
safeDiv _ 0 = Fail.fail "div by zero"
safeDiv a b = return (a `div` b)

main :: IO ()
main = do
  print (safeDiv 10 2 :: Maybe Int)
  print (safeDiv 1 0 :: Maybe Int)
  print (safeDiv 9 3 :: [Int], safeDiv 9 0 :: [Int])
  r <- safeDiv 8 2
  print r
