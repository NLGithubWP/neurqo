SELECT COUNT(*) FROM comments as c, votes as v, users as u WHERE u.Id = c.UserId AND u.Id = v.UserId AND c.CreationDate>='2012-07-20 10:15:32'::timestamp AND u.Reputation>=1 AND u.Reputation<=192;
