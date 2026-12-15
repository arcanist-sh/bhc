-- Control.Monad's ap: qualified in an instance (dlist's (<*>) = Monad.ap),
-- and at the list monad.
import qualified Control.Monad as Monad

newtype Box a = Box a deriving Show

instance Functor Box where
  fmap f (Box a) = Box (f a)

instance Applicative Box where
  pure = Box
  (<*>) = Monad.ap

instance Monad Box where
  Box a >>= f = f a

main :: IO ()
main = print (Box (+ 1) <*> Box (2 :: Int)) >> print ([(+1), (*2)] `Monad.ap` [10, 20 :: Int])
