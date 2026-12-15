combine :: Monoid m => [m] -> m
combine = foldr (<>) mempty

twice :: Semigroup s => s -> s
twice x = x <> x

main :: IO ()
main = do
  print (combine [Just "a", Nothing, Just "b"])
  print (twice (Just [1::Int]))
  print (combine [[1::Int],[2]])
