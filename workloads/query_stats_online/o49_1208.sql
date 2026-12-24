SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND u.CreationDate>='2013-03-18 15:00:50'::timestamp;
