import Data.Monoid
import qualified Data.Map as M

data V = V Int deriving Show
instance Semigroup V where
  V a <> V b = V (a * 10 + b)

firstWord :: String -> Maybe String
firstWord s = case words s of
  (w:_) -> Just w
  [] -> Nothing

main :: IO ()
main = do
  print (Just [1::Int] <> Just [2])
  print (Just (Sum (1::Int)) <> Just (Sum 2))
  print (Just "a" <> Nothing)
  print (Nothing <> Just "b")
  print ((Nothing :: Maybe String) <> Nothing)
  print (mconcat [Just [1::Int], Nothing, Just [3,4]])
  print (mconcat ([] :: [Maybe String]))
  print (Just (Product (3::Int)) <> Just (Product 4) <> Nothing)
  print (Just (V 1) <> Just (V 2) <> Just (V 3))
  print (foldr (<>) Nothing (map firstWord ["hello world", "", "bye"]))
  print (mempty :: Maybe String)
  print (M.unionWith (<>) (M.fromList [(1::Int, Just "x")]) (M.fromList [(1, Just "y"), (2, Nothing)]))
  print (mappend (Just "p") (Just "q"))
