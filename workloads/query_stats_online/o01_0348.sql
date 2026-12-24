SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND b.Date<='2011-01-19 15:41:00'::timestamp AND u.UpVotes>=0;
