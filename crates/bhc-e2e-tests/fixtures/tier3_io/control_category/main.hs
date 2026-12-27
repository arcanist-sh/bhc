module Main where
import Prelude hiding (id, (.))
import qualified Data.Foldable as F
import Control.Category
newtype Op a b = Op { runOp :: b -> a }
instance Category Op where
  id = Op id
  Op f . Op g = Op (g . f)
newtype K m a b = K { runK :: a -> m b }
instance Monad m => Category (K m) where
  id = K return
  K f . K g = K (\a -> g a >>= f)
comp :: (Category cat, Foldable f) => f (cat a a) -> cat a a
comp = F.foldr (>>>) id
main :: IO ()
main = do
  print (comp [(+ 1), (* 2)] (3 :: Int))
  print (runOp (comp [Op (+ 1), Op (* 2)]) (3 :: Int))
  print (runK (comp [K (\x -> [x, x + 1]), K (\x -> [x * 2])]) (3 :: Int))
  print (((+ 1) . (* 2)) (5 :: Int), ((+ 1) >>> (* 2)) (5 :: Int), ((+ 1) <<< (* 2)) (5 :: Int), id 'x')
  print (runK (K (\x -> Just (x + 1)) >>> K (\x -> if x > 3 then Nothing else Just (show x))) (2 :: Int))
